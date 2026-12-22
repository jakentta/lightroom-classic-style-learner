--[[ Runs the plugin outside Lightroom. Lightroom's own functions are replaced by simple
stand-ins, which remember what the plugin did. test_plugin_lua.py starts this, if it finds
a program with Lua 5.1 in it (DaVinci Resolve brings one, fuscript):

    fuscript -l lua plugin_run.lua <plugin folder> <empty folder> [answer of the tool]

It writes one line per case: "ok", or "FAILED" and why. This shows that the plugin does the
right things in the right order. How Lightroom answers can only be seen in Lightroom. ]]

local PLUGIN, WORK, REAL_ANSWER = arg[1], arg[2], arg[3]
local world, loaded, ENV

local function run(name)
  return setfenv(assert(loadfile(PLUGIN .. "/" .. name .. ".lua")), ENV)()
end

-- ------------------------------------------------------------- stand-ins

local function copy(value)
  if type(value) ~= "table" then
    return value
  end
  local result = {}
  for key, item in pairs(value) do
    result[key] = copy(item)
  end
  return result
end

local function exists(path)
  local file = io.open(path, "r")
  if file then
    file:close()
  end
  return file ~= nil
end

local function write(path, text)
  local file = assert(io.open(path, "w"))
  file:write(text)
  file:close()
end

local function read(path)
  local file = io.open(path, "r")
  local text = file and file:read("*a")
  if file then
    file:close()
  end
  return text
end

-- What Lightroom's Auto gives here, for every photo.
local AUTO = { Exposure2012 = 0.5, Contrast2012 = 3, Highlights2012 = -40, Shadows2012 = 30,
               Whites2012 = 10, Blacks2012 = -8, Vibrance = 18, Saturation = 2 }

local function newPhoto(name, settings)
  world.number = world.number + 1
  local photo = { place = world.number, localIdentifier = world.number, hidden = false,
                  path = "C:\\photos\\" .. name, settings = settings or {}, steps = {},
                  label = "" }
  function photo:getRawMetadata(key)
    assert(key == "path", "asked for " .. key)
    return self.path
  end
  function photo:getDevelopSettings()
    return copy(self.settings)
  end
  function photo:applyDevelopSettings(settings, step, flatten)
    assert(world.writing, "changed without write access")
    if settings.AutoTone then
      for key, value in pairs(AUTO) do
        self.settings[key] = flatten and value or -999999
      end
    else
      for key, value in pairs(settings) do
        self.settings[key] = copy(value)
      end
    end
    self.steps[#self.steps + 1] = step
  end
  function photo:setRawMetadata(key, value)
    assert(world.writing, "changed without write access")
    self[key] = value
  end
  world.photos[#world.photos + 1] = photo
  return photo
end

local catalog = {}

function catalog:getTargetPhotos()
  local list = #world.selected > 0 and world.selected or world.photos
  local result = {}
  for number, photo in ipairs(list) do
    result[number] = photo
  end
  return result
end

-- Another table for the same photo: only its number says which one it is.
function catalog:getTargetPhoto()
  local photo = world.selected[1]
  return photo and (world.sameTable and photo or setmetatable({}, { __index = photo }))
end

-- A photo that a filter hides cannot be selected.
function catalog:setSelectedPhotos(photo, others)
  local chosen = {}
  for _, one in ipairs { photo, unpack(others) } do
    local known = world.photos[one.place]
    if not known.hidden and (known ~= chosen[1]) then
      chosen[#chosen + 1] = known
    end
  end
  world.selected = #chosen > 0 and chosen or world.selected
end

-- As Lightroom: "aborted" if it could not write in time, and an error if it may not at all.
function catalog:withWriteAccessDo(name, action, options)
  assert(type(options) == "table" and options.timeout, "no time limit")
  local refused = world.refuse and world.refuse(name)
  if refused == "error" then
    error("write access denied")
  elseif refused then
    return refused
  end
  assert(not world.writing, "write access inside write access")
  world.writing = true
  local ok, problem = pcall(action, {})
  world.writing = false
  if not ok then
    error(problem, 0)
  end
  return "executed"
end

local function filterOf(photo)
  local list = photo.settings.FilterList
  return list and list.Filters[1]
end

local function shownInDevelop()
  return world.module == "develop" and world.selected[1] or nil
end

local modules = {
  LrApplication = { activeCatalog = function() return catalog end },
  LrApplicationView = {
    switchToModule = function(name)
      world.module = name
      world.opened[#world.opened + 1] = name
    end,
    getCurrentModuleName = function() return world.moduleName(world.module) end,
  },
  LrDevelopController = {
    getEnhancePanelState = function()
      local photo = shownInDevelop()
      if not photo then
        return nil
      end
      return { denoiseEnabled = world.ready(photo), denoiseState = filterOf(photo) ~= nil,
               denoiseAmount = 50 }
    end,
    setEnhance = function(kind, on)
      local photo = shownInDevelop()
      assert(kind == "denoise" and on == true)
      if not photo or not world.ready(photo) then
        error("toggleEnhance: denoise - not possible now")
      end
      photo.settings.FilterList = { Filters = { { Images = "made", CompressedSettings = "D50" } } }
      photo.steps[#photo.steps + 1] = "Denoise"
      world.clock = world.clock + 15
      if world.whileDenoising then
        world.whileDenoising()
      end
    end,
    changeDenoiseAmount = function(value)
      local photo = shownInDevelop()
      local filter = photo and filterOf(photo)
      assert(filter, "this photo has no Denoise")
      filter.CompressedSettings = world.digest[value] or "D" .. value
    end,
  },
  LrDialogs = {
    attachErrorDialogToFunctionContext = function(context) context.showsErrors = true end,
    confirm = function(title, text, go, cancel, other)
      world.asked[#world.asked + 1] = { title = title, text = text, go = go, cancel = cancel,
                                        other = other }
      local answer = world.answers[#world.asked] or "ok"
      return answer
    end,
    message = function(title, text, kind)
      world.said[#world.said + 1] = { title = title, text = text, kind = kind }
    end,
  },
  LrFileUtils = {
    exists = function(path) return exists(path) and "file" end,
    delete = function(path) return os.remove(path) end,
    readFile = function(path) return read(path) end,
  },
  LrFunctionContext = {
    callWithContext = function(_, action)
      local context = { cleanup = {} }
      function context:addCleanupHandler(handler)
        self.cleanup[#self.cleanup + 1] = handler
      end
      local ok, problem = pcall(action, context)
      for _, handler in ipairs(context.cleanup) do
        handler()
      end
      if not ok then
        assert(context.showsErrors, problem)
        world.said[#world.said + 1] = { title = "error", text = tostring(problem), kind = "error" }
      end
    end,
  },
  LrPathUtils = {
    getStandardFilePath = function(name)
      assert(name == "temp")
      return WORK
    end,
    child = function(folder, name) return folder .. "\\" .. name end,
    parent = function(path) return (path:gsub("\\[^\\]*$", "")) end,
  },
  LrTasks = {
    startAsyncTask = function(action)
      local ok, problem = pcall(action)
      assert(ok, problem)
    end,
    pcall = pcall,
    sleep = function(seconds)
      world.clock = world.clock + seconds
      if world.whileWaiting then
        world.whileWaiting()
      end
    end,
    execute = function(command)
      world.commands[#world.commands + 1] = command
      return world.execute(command)
    end,
  },
}

setmetatable(modules, { __index = function(_, name) error("the plugin asks for " .. name) end })

-- Can be called as a function, like Lightroom's own: LrProgressScope { title = ... }
modules.LrProgressScope = setmetatable({}, { __call = function(_, options)
  local progress = { title = options.title, captions = {} }
  function progress:setCaption(text) self.captions[#self.captions + 1] = text end
  function progress:setPortionComplete(part, whole) assert(part <= whole) end
  function progress:isCanceled() return world.canceled(self) end
  function progress:done() self.finished = true end
  world.progress = progress
  return progress
end })

-- What Lightroom gives a plugin of Lua itself, as named in its own files. Its plain pcall is
-- left out on purpose: nothing inside it may wait, so the plugin must use LrTasks.pcall.
ENV = setmetatable({
  assert = assert, error = error, getmetatable = getmetatable, ipairs = ipairs, next = next,
  pairs = pairs, select = select, setmetatable = setmetatable, tonumber = tonumber,
  tostring = tostring, type = type, unpack = unpack, math = math, string = string, table = table,
  io = { open = function(path, how)
    if world.cannotWrite and how == "w" then
      return nil, "no"
    end
    return io.open(path, how)
  end },
  os = { clock = os.clock, date = os.date, tmpname = os.tmpname,
         time = function() return 1766400000 + math.floor(world.clock) end },
  import = function(name) return modules[name] end,
  require = function(name)
    if loaded[name] == nil then
      loaded[name] = run(name)
    end
    return loaded[name]
  end,
  _PLUGIN = { path = WORK .. "\\lightroom-plugin\\StyleLearner.lrplugin" },
}, { __index = function(_, name) error("a plugin has no " .. name, 2) end })

local function start(name) -- as Lightroom does for a menu item: every time from the beginning
  loaded = {}
  return run(name)
end

-- ------------------------------------------------------------ the tool

local function text(value)
  if type(value) == "table" then
    local parts = {}
    if #value > 0 or next(value) == nil and value ~= world.empty then
      for _, item in ipairs(value) do
        parts[#parts + 1] = text(item)
      end
      return "[" .. table.concat(parts, ", ") .. "]"
    end
    for key, item in pairs(value) do
      parts[#parts + 1] = string.format("%q", key) .. ": " .. text(item)
    end
    return "{" .. table.concat(parts, ", ") .. "}"
  elseif type(value) == "string" then
    return '"' .. value:gsub('[\\"]', "\\%0") .. '"'
  end
  return tostring(value)
end

-- One photo of the tool's answer; extra changes or adds to it.
local function styled(extra)
  local answer = { skip = "", note = "", label = "", turned_by = "",
                   before = { CameraProfile = "Camera Standard" },
                   straight = { CropTop = 0, CropLeft = 0, CropBottom = 1, CropRight = 1,
                                CropAngle = 0, HasCrop = false },
                   changes = { Highlights2012 = 5, Vibrance = -15 } }
  for key, value in pairs(extra or {}) do
    answer[key] = value
  end
  return answer
end

local function turned(angle, extra)
  local answer = styled(extra)
  answer.straight = nil
  answer.before.CropAngle, answer.before.HasCrop = angle, true
  answer.before.CropTop, answer.before.CropBottom = 0.02, 0.98
  answer.before.CropLeft, answer.before.CropRight = 0.03, 0.97
  return answer
end

local NOISY = { label = "Purple", amount = { value = 35, digest = "D35" } }

-- The tool answers with these photos, in the order it was asked.
local function toolAnswers(photos, problem)
  world.execute = function(command)
    local runner, listing, answer, rest = command:match('^""(.-)" "(.-)" "(.-)"(.*)"$')
    assert(runner and runner:match("run%.cmd$"), "a strange command: " .. command)
    world.asksLevel = rest == " camera-level"
    assert(world.asksLevel or rest == "", "a strange command: " .. command)
    world.listed = {}
    for line in read(listing):gmatch("[^\n]+") do
      world.listed[#world.listed + 1] = line
    end
    write(answer, '{"photos": ' .. text(photos) .. ', "problem": "' .. (problem or "") .. '"}')
    return problem and 1 or 0
  end
end

-- --------------------------------------------------------------- cases

local function newWorld()
  world = { number = 0, clock = 0, photos = {}, selected = {}, module = "library", asked = {},
            answers = {}, said = {}, commands = {}, opened = {}, digest = {},
            ready = function() return true end, canceled = function() return false end,
            moduleName = function(name) return name end, execute = function() return 1 end }
  os.remove(WORK .. "\\style-learner-busy.txt")
  os.remove(WORK .. "\\reports\\plugin-log.txt")
  os.remove(WORK .. "\\reports\\last-learned.txt")
end

local function case(name, body)
  newWorld()
  local ok, problem = xpcall(body, function(what) return debug.traceback(tostring(what), 2) end)
  io.write(ok and "ok " or "FAILED ", name,
           ok and "" or ": " .. tostring(problem):gsub("\n", " | "):sub(1, 700), "\n")
end

local function same(found, wanted, what)
  if found ~= wanted then
    error((what or "value") .. ": " .. tostring(found) .. " instead of " .. tostring(wanted), 2)
  end
end

local function has(whole, part)
  if not whole or not whole:find(part, 1, true) then
    error("'" .. part .. "' is not in: " .. tostring(whole), 2)
  end
end

local function hasNot(whole, part)
  if whole and whole:find(part, 1, true) then
    error("'" .. part .. "' is in: " .. whole, 2)
  end
end

local function lastWords()
  return world.said[#world.said] and world.said[#world.said].text
end

local function select(...)
  world.selected = { ... }
end

local function steps(photo)
  return table.concat(photo.steps, " > ")
end

case("nothing selected: stops", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  start("ApplyStyle")
  has(lastWords(), "Select the photos first")
  same(#world.commands, 0, "commands")
  same(#one.steps + #two.steps, 0, "steps")
end)

case("cancel: changes nothing", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  world.answers = { "cancel" }
  start("ApplyStyle")
  same(#world.commands + #photo.steps + #world.said, 0)
end)

case("styles the photos, in the right order", function()
  local one, two, three = newPhoto("1.NEF"), newPhoto("2.jpg"), newPhoto("3.NEF")
  select(one, two, three)
  toolAnswers { turned(-1.5), { skip = "not a RAW photo", note = "" }, styled(NOISY) }
  start("ApplyStyle")
  same(world.asksLevel, false, "asks for the level")
  same(table.concat(world.listed, "|"), "C:\\photos\\1.NEF|C:\\photos\\2.jpg|C:\\photos\\3.NEF")
  same(steps(one), "My style > Auto Settings > My usual changes")
  same(steps(three), "My style > Auto Settings > My usual changes > Denoise")
  same(#two.steps, 0, "steps of the photo that is left alone")
  same(one.settings.CropAngle, -1.5)
  same(one.settings.Highlights2012, -35)
  same(one.settings.Vibrance, 3)
  same(one.settings.Exposure2012, 0.5)
  same(one.label .. three.label, "Purple", "labels")
  same(filterOf(three).CompressedSettings, "D35")
  same(filterOf(one), nil)
  has(lastWords(), "2 photos have your style")
  has(lastWords(), "1 of 1 noisy")
  has(lastWords(), "1 left alone: not a RAW photo")
  same(world.module, "library")
  same(#world.selected, 3, "selected at the end")
  same(world.progress.finished, true)
end)

case("no noisy photo: Develop is not opened", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(two, one)
  toolAnswers { styled(), styled() }
  start("ApplyStyle")
  same(#world.opened, 0, "modules opened")
  same(world.selected[1], two, "the photo in front")
  hasNot(lastWords(), "noisy")
end)

case("started from Develop: ends in Develop, with the same photo in front", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(two, one)
  world.module = "develop"
  toolAnswers { styled(NOISY), styled(NOISY) }
  start("ApplyStyle")
  same(world.module, "develop")
  same(world.selected[1], two, "the photo in front")
  same(#world.selected, 2, "selected at the end")
  has(lastWords(), "2 of 2 noisy")
end)

for name, way in pairs {
  ["a long name"] = function(name) return "com.adobe.ag." .. name end,
  ["no name"] = function() error("not known here") end,
} do
  case("Lightroom gives " .. name .. " for its modules", function()
    local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
    select(one, two)
    world.moduleName = way
    toolAnswers { styled(NOISY), styled(NOISY) }
    start("ApplyStyle")
    has(lastWords(), "2 of 2 noisy")
    same(world.module, "library")
  end)
end

case("one photo is not called photos", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled() }
  start("ApplyStyle")
  hasNot(world.asked[1].title, "1 photos")
  hasNot(lastWords(), "1 photos")
end)

case("by the camera's level", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.ORF")
  select(one, two)
  toolAnswers { turned(0.4, { turned_by = "level" }), styled { turned_by = "no level" } }
  start("ApplyStyleByLevel")
  same(world.asksLevel, true, "asks for the level")
  has(world.asked[1].text, "level")
  has(lastWords(), "1 of them has no usable level")
end)

case("sliders stay within their limits", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled { changes = { Vibrance = 95, Highlights2012 = -90, Exposure2012 = 9 } } }
  start("ApplyStyle")
  same(photo.settings.Vibrance, 100)
  same(photo.settings.Highlights2012, -100)
  same(photo.settings.Exposure2012, 5)
end)

for _, way in ipairs { "error", "aborted" } do
  for _, step in ipairs { "My style: settings", "Auto", "My usual changes", "Label" } do
    case("Lightroom refuses " .. step .. " (" .. way .. "): it is told", function()
      local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
      select(one, two)
      local count = 0
      world.refuse = function(name)
        count = count + (name == step and 1 or 0)
        return name == step and count == 1 and way or nil
      end
      toolAnswers { styled { label = "Purple" }, styled { label = "Purple" } }
      start("ApplyStyle")
      same(steps(two), "My style > Auto Settings > My usual changes")
      has(lastWords(), "1 photo has your style")
      has(lastWords(), "refused the changes for 1 photo.")
      has(lastWords(), "is selected now")
      if step ~= "My usual changes" and step ~= "Label" then
        -- The usual changes belong on top of Auto. Without Auto they must not be made.
        hasNot(steps(one), "My usual changes")
      end
      -- The photo that did not work out is selected, so that it can be tried again.
      same(#world.selected, 1, "selected at the end")
      same(world.selected[1], one)
    end)
  end
end

case("a second run without a turn takes the first one away", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { turned(-1.5) }
  start("ApplyStyle")
  same(photo.settings.CropAngle, -1.5)
  toolAnswers { styled { turned_by = "level" } }
  start("ApplyStyleByLevel")
  same(photo.settings.CropAngle, 0, "the turn")
  same(photo.settings.CropLeft, 0, "left side")
  same(photo.settings.HasCrop, false, "HasCrop")
end)

-- What the other menu item does with the photo of these cases.
local LEVEL = { CropAngle = -0.8, CropTop = 0.01, CropLeft = 0.02, CropBottom = 0.99,
                CropRight = 0.98, HasCrop = true, CropConstrainToWarp = 0 }

case("the turn by the level goes, when the usual item finds none", function()
  local photo = newPhoto("1.NEF", { CropAngle = -0.80000001, CropTop = 0.01, CropLeft = 0.02,
                                    CropBottom = 0.99, CropRight = 0.98 })
  select(photo)
  toolAnswers { styled { level_turn = LEVEL } }
  start("ApplyStyle")
  same(photo.settings.CropAngle, 0, "the turn")
  same(photo.settings.CropBottom, 1, "the bottom")
end)

case("a turn made by hand stays, when the usual item finds none", function()
  for _, answer in ipairs { styled(), styled { level_turn = LEVEL } } do
    -- The same angle as the level's, but another frame.
    local photo = newPhoto("1.NEF", { CropAngle = -0.8, CropTop = 0.2, CropLeft = 0.2,
                                      CropBottom = 0.7, CropRight = 0.7, HasCrop = true })
    select(photo)
    toolAnswers { answer }
    start("ApplyStyle")
    same(photo.settings.CropAngle, -0.8, "the turn")
    same(photo.settings.CropTop, 0.2, "the top")
  end
end)

case("an Olympus photo in 3:2 becomes straight in its own frame", function()
  local photo = newPhoto("1.ORF", { CropAngle = 2, CropTop = 0.1, CropLeft = 0, CropBottom = 0.9,
                                    CropRight = 1 })
  select(photo)
  toolAnswers { styled { turned_by = "level", straight = {
    CropAngle = 0, CropTop = 0.0556, CropLeft = 0, CropBottom = 0.9444, CropRight = 1,
    HasCrop = true } } }
  start("ApplyStyleByLevel")
  same(photo.settings.CropAngle, 0)
  same(photo.settings.CropTop, 0.0556)
  same(photo.settings.HasCrop, true)
end)

case("a crop without a turn stays", function()
  local photo = newPhoto("1.NEF", { CropLeft = 0.2, CropRight = 0.9, HasCrop = true })
  select(photo)
  toolAnswers { styled() }
  start("ApplyStyle")
  same(photo.settings.CropLeft, 0.2)
  same(photo.settings.HasCrop, true)
end)

case("the tool gives no answer", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  start("ApplyStyle")
  has(lastWords(), "gave no answer")
  same(#photo.steps, 0)
  same(world.progress.finished, true)
end)

case("the tool has a problem", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers({}, "Nothing is learned yet.")
  start("ApplyStyle")
  same(lastWords(), "Nothing is learned yet.")
  same(#photo.steps, 0)
end)

case("a photo that could not be measured is told", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(one, two)
  toolAnswers { styled { note = "measuring: Data error" }, styled() }
  start("ApplyStyle")
  has(lastWords(), "2 photos have your style")
  has(lastWords(), "1 of them could not be measured")
end)

case("stopped halfway", function()
  local one, two, three = newPhoto("1.NEF"), newPhoto("2.NEF"), newPhoto("3.NEF")
  select(one, two, three)
  world.canceled = function() return #one.steps > 0 end
  toolAnswers { styled(NOISY), styled(), styled() }
  start("ApplyStyle")
  same(#two.steps + #three.steps, 0)
  has(lastWords(), "1 photo has your style")
  has(lastWords(), "2 were not reached")
  has(lastWords(), "0 of 1 noisy")
  same(#world.opened, 0, "modules opened")
  same(#world.selected, 3, "selected at the end")
end)

case("stopped during Denoise", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(one, two)
  world.canceled = function() return filterOf(one) ~= nil end
  toolAnswers { styled(NOISY), styled(NOISY) }
  start("ApplyStyle")
  has(lastWords(), "1 of 2 noisy")
  same(filterOf(two), nil)
  same(world.module, "library")
  same(#world.selected, 2, "selected at the end")
end)

case("a second run while the first one works: asks first", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(one)
  toolAnswers { styled(NOISY) }
  local first = world.execute
  world.execute = function(command)
    world.execute = function() error("the second run must not start") end
    world.answers = { "ok", "ok" }
    select(two)
    start("ApplyStyle") -- the first run is still reading photos
    has(world.asked[#world.asked].text, "still")
    same(#two.steps, 0)
    select(one)
    return first(command)
  end
  start("ApplyStyle")
  same(steps(one), "My style > Auto Settings > My usual changes > Denoise")
  -- After the first one has finished there is no question any more.
  world.asked, world.answers = {}, {}
  select(two)
  toolAnswers { styled() }
  start("ApplyStyle")
  same(#world.asked, 1, "questions")
  same(steps(two), "My style > Auto Settings > My usual changes")
end)

case("a run that was cut off does not block for ever", function()
  write(WORK .. "\\style-learner-busy.txt", tostring(ENV.os.time() - 3600))
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled() }
  start("ApplyStyle")
  same(#world.asked, 1, "questions")
  same(#photo.steps, 3, "steps")
end)

case("a second run can be started anyway", function()
  write(WORK .. "\\style-learner-busy.txt", tostring(ENV.os.time() - 60))
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled() }
  world.answers = { "cancel", "ok" } -- the second button of the first question
  start("ApplyStyle")
  same(world.asked[1].cancel, "Start anyway")
  same(#photo.steps, 3, "steps")
end)

case("the list of photos cannot be written", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  world.cannotWrite = true
  start("ApplyStyle")
  has(lastWords(), "could not be written")
  same(#world.commands + #photo.steps, 0)
end)

case("an error in the plugin is shown, and the next run can start", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled { changes = "nonsense" } }
  start("ApplyStyle")
  same(world.said[#world.said].kind, "error")
  toolAnswers { styled() }
  world.asked = {}
  start("ApplyStyle")
  same(#world.asked, 1, "questions")
  has(lastWords(), "1 photo has your style")
end)

case("no files are left behind", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled() }
  start("ApplyStyle")
  local _, listing, answer = world.commands[1]:match('^""(.-)" "(.-)" "(.-)"')
  same(exists(listing), false, "the list of photos is still there")
  same(exists(answer), false, "the answer is still there")
end)

case("Denoise: another photo is clicked while waiting", function()
  local one, two, other = newPhoto("1.NEF"), newPhoto("2.NEF"), newPhoto("other.NEF")
  select(one, two)
  toolAnswers { styled(NOISY), styled(NOISY) }
  local clicked = false
  world.whileWaiting = function()
    if world.module == "develop" and not clicked and world.selected[1] == two then
      clicked = true
      select(other)
    end
  end
  start("ApplyStyle")
  same(clicked, true, "clicked")
  same(#other.steps, 0, "steps of the photo that was clicked")
  same(filterOf(one).CompressedSettings, "D35")
  same(filterOf(two).CompressedSettings, "D35")
  has(lastWords(), "2 of 2 noisy")
end)

case("Denoise: another photo is clicked while it runs", function()
  local one, other = newPhoto("1.NEF"), newPhoto("other.NEF")
  other.settings.FilterList = { Filters = { { Images = "made", CompressedSettings = "D70" } } }
  select(one)
  toolAnswers { styled(NOISY) }
  world.whileDenoising = function() select(other) end
  start("ApplyStyle")
  same(filterOf(other).CompressedSettings, "D70", "amount of the other photo")
  same(filterOf(one).CompressedSettings, "D35")
  has(lastWords(), "1 of 1 noisy")
end)

-- Nothing and nothing must not count as the same photo.
for name, noNumber in pairs {
  ["gives no number"] = function() return nil end,
  ["gives an error for the number"] = function(_, key) error("a photo has no " .. key) end,
} do
  for _, sameTable in ipairs { true, false } do
    case("Lightroom " .. name .. (sameTable and "" or ", and never the same photo twice"), function()
      local one, other = newPhoto("1.NEF"), newPhoto("other.NEF")
      for _, photo in ipairs { one, other } do
        photo.localIdentifier = nil
        setmetatable(photo, { __index = noNumber })
      end
      select(one)
      world.sameTable = sameTable
      toolAnswers { styled(NOISY) }
      local clicks = 0
      world.whileWaiting = function()
        if world.module == "develop" and world.selected[1] == one and clicks < 3 then
          clicks = clicks + 1
          select(other)
        end
      end
      start("ApplyStyle")
      same(filterOf(other), nil, "Denoise of the photo that was clicked")
      has(lastWords(), "1 photo has your style")
      has(lastWords(), (sameTable and "1" or "0") .. " of 1 noisy")
    end)
  end
end

case("Denoise: Library is opened while waiting", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(one, two)
  toolAnswers { styled(NOISY), styled(NOISY) }
  local left = false
  world.whileWaiting = function()
    if world.selected[1] == two and not left and world.module == "develop" then
      left, world.module = true, "library"
    end
  end
  start("ApplyStyle")
  same(left, true, "left Develop")
  has(lastWords(), "2 of 2 noisy")
end)

case("Denoise: a photo that never gets ready is told", function()
  local one, two = newPhoto("1.NEF"), newPhoto("2.NEF")
  select(one, two)
  world.ready = function(photo) return photo == two end
  toolAnswers { styled(NOISY), styled(NOISY) }
  start("ApplyStyle")
  has(lastWords(), "2 photos have your style")
  has(lastWords(), "1 of 2 noisy")
  hasNot(lastWords(), "refused")
  same(filterOf(one), nil)
  same(#world.selected, 1, "selected at the end")
  same(world.selected[1], one)
end)

case("Denoise: a photo that a filter hides, and no other gets it instead", function()
  local one, other = newPhoto("1.NEF"), newPhoto("other.NEF")
  select(one)
  toolAnswers { styled(NOISY) }
  local first = world.execute
  world.execute = function(command)
    one.hidden = true -- for example because it has a label now
    world.selected = { other }
    return first(command)
  end
  start("ApplyStyle")
  same(#other.steps, 0, "steps of the other photo")
  has(lastWords(), "0 of 1 noisy")
end)

case("Denoise: someone keeps clicking other photos", function()
  local one, other = newPhoto("1.NEF"), newPhoto("other.NEF")
  select(one)
  toolAnswers { styled(NOISY) }
  world.whileWaiting = function() select(other) end
  start("ApplyStyle")
  same(#other.steps, 0, "steps of the other photo")
  has(lastWords(), "0 of 1 noisy")
  assert(world.clock < 120, "waits for too long")
end)

case("Denoise: the amount does not stay", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled { label = "Purple", amount = { value = 35, digest = "something else" } } }
  start("ApplyStyle")
  has(lastWords(), "0 of 1 noisy")
end)

case("Denoise: a photo that has it already only gets the amount", function()
  local photo = newPhoto("1.NEF")
  photo.settings.FilterList = { Filters = { { Images = "made", CompressedSettings = "D70" } } }
  select(photo)
  toolAnswers { styled(NOISY) }
  start("ApplyStyle")
  same(filterOf(photo).CompressedSettings, "D35")
  hasNot(steps(photo), "Denoise")
end)

case("learning: cancel does nothing", function()
  world.answers = { "cancel" }
  start("LearnFromEdits")
  same(#world.commands, 0, "commands")
end)

case("learning: starts the window", function()
  world.execute = function() return 0 end
  start("LearnFromEdits")
  same(world.commands[1],
       'start "Style Learner" "' .. ENV._PLUGIN.path .. '\\learn.cmd"')
  same(#world.said, 0, "messages")
  hasNot(world.asked[1].text, "Plug-in Manager")
end)

case("learning: a problem with the start is told", function()
  world.execute = function() return 1 end
  start("LearnFromEdits")
  has(lastWords(), "could not be started")
end)

case("learning: not while photos are being styled", function()
  local photo = newPhoto("1.NEF")
  select(photo)
  toolAnswers { styled() }
  local first = world.execute
  world.execute = function(command)
    world.answers = { "ok", "ok" }
    start("LearnFromEdits")
    has(world.asked[#world.asked].text, "still")
    same(#world.commands, 1, "commands")
    return first(command)
  end
  start("ApplyStyle")
  same(#photo.steps, 3, "steps")
end)

local function panel()
  local made, factory = {}, {}
  setmetatable(factory, { __index = function(_, kind)
    return function(_, options)
      options.kind = kind
      made[#made + 1] = options
      return options
    end
  end })
  local sections = start("Panel").sectionsForTopOfDialog(factory, {})
  same(sections[1].title, "My style")
  local shown = {}
  for _, part in ipairs(made) do
    shown[part.kind] = (shown[part.kind] or "") .. (part.title or "") .. "\n"
    if part.kind == "push_button" then
      shown.action = part.action
    end
  end
  return shown
end

case("the panel: nothing is known yet", function()
  has(panel().static_text, "not known when")
end)

case("the panel: the note and the button", function()
  write(WORK .. "\\reports\\last-learned.txt", "Last learned: today.\n")
  local shown = panel()
  has(shown.static_text, "Last learned: today.")
  has(shown.push_button, "Learn")
  world.execute = function() return 0 end
  shown.action()
  has(world.asked[1].text, "Plug-in Manager")
  same(#world.commands, 1, "commands")
end)

case("reads the tool's answer", function()
  local json = start("Json")
  local found = json.decode('{"a": [1, -0.05, 1e-05, 2.5E+3], "b": {}, "c": [], "d": true, '
    .. '"e": false, "f": null, "g": "\\u00e4\\u20ac \\ud83d\\ude00 \\"x\\" C:\\\\p\\n", '
    .. '"h": [null, {"i": 3}]} ')
  same(found.a[2], -0.05)
  same(found.a[3], 1e-05)
  same(found.a[4], 2500)
  same(next(found.b), nil)
  same(#found.c, 0)
  same(found.d, true)
  same(found.e, false)
  same(found.f, nil)
  same(found.g, "\195\164\226\130\172 \240\159\152\128 \"x\" C:\\p\n")
  same(found.h[2].i, 3)
  for _, bad in ipairs { "", "{", '{"a": }', "[1, 2", '{"a" 1}', "nonsense" } do
    same(pcall(json.decode, bad), false, "accepts " .. bad)
  end
end)

case("every file of the plugin can be read", function()
  local info = start("Info")
  same(info.LrPluginInfoProvider, "Panel.lua")
  for _, menu in ipairs { info.LrLibraryMenuItems, info.LrExportMenuItems } do
    same(#menu, 3, "menu items")
    for _, item in ipairs(menu) do
      assert(loadfile(PLUGIN .. "/" .. item.file))
    end
  end
end)

-- The whole answer that the tool gave in test_plugin_lua.py. What the photos are like after it
-- is written out, for that test to judge.
if REAL_ANSWER then
  case("the tool's real answer", function()
    local answer = start("Json").decode(read(REAL_ANSWER))
    for number, one in ipairs(answer.photos) do
      newPhoto(number .. ".NEF")
      if one.amount then
        world.digest[one.amount.value] = one.amount.digest
      end
    end
    select(unpack(world.photos))
    world.execute = function(command)
      local target = command:match('^"".-" ".-" "(.-)"')
      write(target, read(REAL_ANSWER))
      return 0
    end
    start("ApplyStyle")
    for number, photo in ipairs(world.photos) do
      photo.settings.Look, photo.settings.FilterList = nil, nil
      local parts = {}
      for key, value in pairs(photo.settings) do
        parts[#parts + 1] = key .. "=" .. tostring(value)
      end
      table.sort(parts)
      io.write("photo ", number, " [", photo.label, "] ", steps(photo), " | ",
               table.concat(parts, " "), "\n")
    end
    io.write("said ", (lastWords():gsub("\n", " ")), "\n")
  end)
end

io.write("all cases were run\n")
