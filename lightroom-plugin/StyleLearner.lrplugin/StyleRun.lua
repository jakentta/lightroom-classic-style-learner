--[[ Applies your style to the selected photos. Both menu items use this:
ApplyStyle.lua straightens by the tool's guess, ApplyStyleByLevel.lua by the camera's level.

The tool on this PC reads the photos and answers with the settings. Then, for each photo:
the settings that come before Auto (profile, lens corrections, masking, a turn),
Lightroom's own Auto, and your usual changes on top of Auto. Noisy photos also get
a colour label and Denoise. Each step is a history step of the photo, so it can be undone.

What happened is written to reports\plugin-log.txt in the project folder, without photo
names. ]]

local LrApplication = import "LrApplication"
local LrApplicationView = import "LrApplicationView"
local LrDevelopController = import "LrDevelopController"
local LrDialogs = import "LrDialogs"
local LrFileUtils = import "LrFileUtils"
local LrFunctionContext = import "LrFunctionContext"
local LrPathUtils = import "LrPathUtils"
local LrProgressScope = import "LrProgressScope"
local LrTasks = import "LrTasks"

local Json = require "Json"
local Project = require "Project"

local PROJECT, log = Project.folder, Project.log
local TITLE = "Apply my style"
local DENOISE_WAIT = 180 -- seconds for one photo; Denoise takes a few
local READY_WAIT = 30 -- seconds for Develop to open a photo before Denoise can be switched on
local SETTLED = 2 -- seconds; before that the panel may still show the photo before it
local LIMITS = { Exposure2012 = 5 }
local WHOLE = { CropAngle = 0, CropTop = 0, CropLeft = 0, CropBottom = 1, CropRight = 1 }
local PLUGIN_VERSION = "0.7" -- the same as VERSION in Info.lua

local function describe(value)
  if type(value) ~= "table" then
    return tostring(value)
  end
  local keys = {}
  for key in pairs(value) do
    keys[#keys + 1] = tostring(key)
  end
  table.sort(keys)
  return "{" .. table.concat(keys, ",") .. "}"
end

local function try(what, action)
  local ok, problem = LrTasks.pcall(action)
  if not ok then
    log(what .. " FAILED: " .. tostring(problem))
  end
  return ok
end

-- True if the change was made. If Lightroom could not write in time, for example during a
-- long import, it answers "aborted" and gives no error.
local function write(catalog, name, action)
  local answer
  local ok = try(name, function()
    answer = catalog:withWriteAccessDo(name, action, { timeout = 120 })
  end)
  if ok and answer == "aborted" then
    log(name .. " FAILED: Lightroom was busy for too long")
    return false
  end
  return ok
end

local function limited(key, value)
  local limit = LIMITS[key] or 100
  return math.max(-limit, math.min(limit, value))
end

-- "1 photo has", "2 photos have"
local function counted(number, one, many)
  return number .. " " .. (number == 1 and one or many)
end

-- ------------------------------------------------------------- the tool

local function askTool(photos, progress, byLevel)
  local temp = LrPathUtils.getStandardFilePath("temp")
  local mark = os.time() -- so that two runs never read each other's answer
  local listing = LrPathUtils.child(temp, "style-learner-photos-" .. mark .. ".txt")
  local answerPath = LrPathUtils.child(temp, "style-learner-answer-" .. mark .. ".json")
  local file = io.open(listing, "w")
  if not file then
    return nil, "The list of photos could not be written in " .. temp .. "."
  end
  for _, photo in ipairs(photos) do
    file:write(photo:getRawMetadata("path"), "\n")
  end
  file:close()
  progress:setCaption("Reading " .. counted(#photos, "photo", "photos")
    .. " (about a second each)")
  local runner = LrPathUtils.child(_PLUGIN.path, "run.cmd")
  -- Windows needs the whole command in one more pair of quotes.
  local command = '""' .. runner .. '" "' .. listing .. '" "' .. answerPath .. '"'
      .. (byLevel and " camera-level" or "") .. '"'
  local code = LrTasks.execute(command)
  log("the tool finished with code " .. tostring(code))
  LrFileUtils.delete(listing)
  if not LrFileUtils.exists(answerPath) then
    return nil, "The tool gave no answer. Is the project still in " .. PROJECT .. "?"
  end
  local text = LrFileUtils.readFile(answerPath)
  LrFileUtils.delete(answerPath)
  local answer = Json.decode(text)
  if answer.problem and answer.problem ~= "" then
    return nil, answer.problem
  end
  return answer.photos
end

-- ----------------------------------------------------------- one photo

-- Lightroom keeps these numbers exactly as they were given.
local function hasCrop(now, crop)
  for side, usual in pairs(WHOLE) do
    if math.abs((now[side] or usual) - (crop[side] or usual)) > 0.0001 then
      return false
    end
  end
  return true
end

-- The photo gets no turn now, but it may have one from an earlier run. By the camera's level
-- it becomes straight in any case, because that is what was asked. Otherwise only the turn
-- that the other menu item makes is taken back, so that one made by hand stays.
local function mustBeStraight(answer, now)
  if not answer.straight or (now.CropAngle or 0) == 0 then
    return false
  end
  return answer.turned_by == "level"
      or (answer.level_turn ~= nil and hasCrop(now, answer.level_turn))
end

-- False if Lightroom refused a step. The next steps build on it, so they are left out.
local function applyOne(catalog, photo, answer, number)
  local before = {}
  for key, value in pairs(answer.before or {}) do
    before[key] = value
  end
  if mustBeStraight(answer, photo:getDevelopSettings()) then
    for key, value in pairs(answer.straight) do
      before[key] = value
    end
    log("photo " .. number .. ": the turn of an earlier run is taken back")
  end
  if not write(catalog, "My style: settings", function()
    photo:applyDevelopSettings(before, "My style", false)
  end) then
    return false
  end
  if not write(catalog, "Auto", function()
    photo:applyDevelopSettings({ AutoTone = true }, "Auto Settings", true)
  end) then
    return false
  end
  local now = photo:getDevelopSettings()
  local changed, seen = {}, {}
  for key, change in pairs(answer.changes or {}) do
    local value = now[key]
    seen[#seen + 1] = key .. "=" .. tostring(value)
    if type(value) == "number" and value > -999999 then
      changed[key] = limited(key, value + change)
    end
  end
  log("photo " .. number .. ": after Auto " .. table.concat(seen, " ") .. ", Exposure "
      .. tostring(now.Exposure2012))
  if next(changed) then
    if not write(catalog, "My usual changes", function()
      photo:applyDevelopSettings(changed, "My usual changes", false)
    end) then
      return false
    end
    local after = photo:getDevelopSettings()
    local seenAfter = {}
    for key in pairs(changed) do
      seenAfter[#seenAfter + 1] = key .. "=" .. tostring(after[key])
    end
    log("photo " .. number .. ": after my changes " .. table.concat(seenAfter, " "))
  end
  if number == 1 then
    log("photo 1 settings now: " .. describe(photo:getDevelopSettings()))
  end
  if answer.label and answer.label ~= "" then
    return write(catalog, "Label", function()
      photo:setRawMetadata("label", answer.label)
    end)
  end
  return true
end

-- ------------------------------------------------- Denoise, in Develop

local function filterOf(photo)
  local list = photo:getDevelopSettings().FilterList
  return list and list.Filters and list.Filters[1]
end

local function enhanceTable()
  local ok, state = LrTasks.pcall(function() return LrDevelopController.getEnhancePanelState() end)
  if ok and type(state) == "table" then
    return state
  end
  return nil
end

local function enhanceState()
  local state = enhanceTable()
  if not state then
    return "unknown"
  end
  return "on " .. tostring(state.denoiseEnabled) .. ", run " .. tostring(state.denoiseState)
      .. ", amount " .. tostring(state.denoiseAmount)
end

-- Only the photo's own settings: the panel may still show the photo before it.
local function isRun(photo)
  local filter = filterOf(photo)
  return filter ~= nil and filter.Images ~= nil
end

-- The module that is open, for example "library". Nil if Lightroom does not say.
local function moduleName()
  local ok, name = LrTasks.pcall(function() return LrApplicationView.getCurrentModuleName() end)
  return ok and type(name) == "string" and string.lower(name) or nil
end

local function isDevelop(name)
  return name ~= nil and string.find(name, "develop", 1, true) ~= nil
end

-- Lightroom may give another object for the same photo, so the photo's number counts too. No
-- number at all is not the same number.
local function isSame(one, other)
  if one == other then
    return true
  end
  local ok, equal = LrTasks.pcall(function()
    return one.localIdentifier ~= nil and one.localIdentifier == other.localIdentifier
  end)
  return ok and equal == true
end

-- Whether it is this photo that Develop works on. Another one may have been clicked, and then
-- that one would get the Denoise.
local function isOpen(catalog, photo)
  local shown, name = catalog:getTargetPhoto(), moduleName()
  return shown ~= nil and isSame(shown, photo) and (name == nil or isDevelop(name))
end

local function show(catalog, photo)
  if not isDevelop(moduleName()) then
    LrApplicationView.switchToModule("develop")
  end
  catalog:setSelectedPhotos(photo, {})
end

-- Opens a photo in Develop and waits until Denoise can be switched on. Before that, Lightroom
-- refuses it (seen with a large DNG). If something else is clicked meanwhile, it begins again.
-- False if the photo is not surely open in the end: another one could get the Denoise then.
local function open(catalog, photo)
  local waited, shownFor = 0, 0
  show(catalog, photo)
  while waited < READY_WAIT do
    LrTasks.sleep(0.5)
    waited, shownFor = waited + 0.5, shownFor + 0.5
    if not isOpen(catalog, photo) then
      show(catalog, photo)
      shownFor = 0
    elseif shownFor >= SETTLED then
      local state = enhanceTable()
      if state and state.denoiseEnabled then
        break
      end
    end
  end
  return shownFor >= SETTLED, waited
end

-- Denoise as when you tick it in the Detail panel: Lightroom runs it there at once.
local function denoiseOne(catalog, item)
  local photo, number = item.photo, item.number
  local opened, waited = open(catalog, photo)
  log("photo " .. number .. ": " .. (opened and "ready" or "NOT open") .. " after " .. waited
      .. " s, " .. enhanceState() .. ", in " .. tostring(moduleName()))
  if not opened then
    return false
  end
  if not isRun(photo) then
    local started = false
    for attempt = 1, 3 do
      if not isOpen(catalog, photo) then
        break
      end
      if try("setEnhance, try " .. attempt, function()
        LrDevelopController.setEnhance("denoise", true)
      end) then
        started = true
        break
      end
      LrTasks.sleep(2)
    end
    if not started then
      return false
    end
    waited = 0
    while waited < DENOISE_WAIT and not isRun(photo) do
      LrTasks.sleep(1)
      waited = waited + 1
    end
    log("photo " .. number .. ": Denoise run after " .. waited .. " more s: " .. tostring(isRun(photo)))
    if not isRun(photo) then
      return false
    end
  end
  if isOpen(catalog, photo) or open(catalog, photo) then
    try("changeDenoiseAmount", function()
      LrDevelopController.changeDenoiseAmount(item.amount.value)
    end)
    LrTasks.sleep(2)
  end
  local filter = filterOf(photo)
  local right = filter ~= nil and filter.CompressedSettings == item.amount.digest
  log("photo " .. number .. ": amount " .. item.amount.value .. " kept: " .. tostring(right)
      .. ", " .. enhanceState())
  return right
end

-- How many worked out, and the photos where it did not.
local function denoiseAll(catalog, noisy, progress)
  local done, failed = 0, {}
  LrApplicationView.switchToModule("develop")
  LrTasks.sleep(2)
  for count, item in ipairs(noisy) do
    if progress:isCanceled() then
      break
    end
    Project.writeNote()
    progress:setCaption("Denoise in Develop: photo " .. count .. " of " .. #noisy)
    if denoiseOne(catalog, item) then
      done = done + 1
    else
      failed[#failed + 1] = item.photo
    end
  end
  return done, failed
end

-- ----------------------------------------------------------- all photos

-- Applies the answers, and counts what there is to say about them.
local function applyAll(catalog, photos, answers, progress)
  local found = { styled = 0, noLevel = 0, notMeasured = 0, notReached = 0, reasons = {},
                  noisy = {}, refused = {} }
  for number, photo in ipairs(photos) do
    if progress:isCanceled() then
      found.notReached = #photos - number + 1
      break
    end
    Project.writeNote()
    progress:setPortionComplete(number - 1, #photos)
    progress:setCaption("Applying to photo " .. number .. " of " .. #photos)
    local answer = answers[number]
    if not answer or (answer.skip and answer.skip ~= "") then
      local why = answer and answer.skip or "no answer"
      found.reasons[why] = (found.reasons[why] or 0) + 1
    elseif not applyOne(catalog, photo, answer, number) then
      found.refused[#found.refused + 1] = photo
    else
      found.styled = found.styled + 1
      if answer.note and answer.note ~= "" then
        found.notMeasured = found.notMeasured + 1
        log("photo " .. number .. ": " .. answer.note)
      elseif answer.turned_by == "no level" then
        found.noLevel = found.noLevel + 1
      end
      if answer.amount then
        found.noisy[#found.noisy + 1] = { photo = photo, amount = answer.amount, number = number }
      end
    end
  end
  return found
end

local function summary(found, denoised, again)
  local lines = { counted(found.styled, "photo has", "photos have") .. " your style." }
  if found.noLevel > 0 then
    lines[#lines + 1] = found.noLevel .. " of them " .. (found.noLevel == 1
        and "has no usable level from the camera, so the tool straightened it by its own guess."
        or "have no usable level from the camera, so the tool straightened them by its own guess.")
  end
  if found.notMeasured > 0 then
    lines[#lines + 1] = found.notMeasured .. " of them could not be measured, so "
        .. (found.notMeasured == 1 and "it is" or "they are") .. " not straightened."
  end
  if #found.noisy > 0 then
    lines[#lines + 1] = "Denoise is done for " .. denoised .. " of " .. #found.noisy
        .. " noisy photos."
  end
  if #found.refused > 0 then
    lines[#lines + 1] = "Lightroom refused the changes for "
        .. counted(#found.refused, "photo", "photos") .. "."
  end
  for why, count in pairs(found.reasons) do
    lines[#lines + 1] = count .. " left alone: " .. why
  end
  if found.notReached > 0 then
    lines[#lines + 1] = "You stopped it: "
        .. counted(found.notReached, "was not reached.", "were not reached.")
  end
  if #again > 0 then
    lines[#lines + 1] = #again == 1 and "The photo that did not work out is selected now."
        or "The " .. #again .. " photos that did not work out are selected now."
  end
  return lines
end

-- byLevel: straighten by the camera's own level, for a shoot where you want that.
local function run(byLevel)
  LrTasks.startAsyncTask(function()
    LrFunctionContext.callWithContext(TITLE, function(context)
      LrDialogs.attachErrorDialogToFunctionContext(context)
      if Project.mustWait(TITLE) then
        return
      end
      local catalog = LrApplication.activeCatalog()
      local photos, active = catalog:getTargetPhotos(), catalog:getTargetPhoto()
      -- With nothing selected, Lightroom gives every photo in the filmstrip instead, and
      -- that would replace hand edits. getTargetPhoto is nil then.
      if #photos == 0 or active == nil then
        log("nothing selected (" .. #photos .. " in the filmstrip), stopped")
        LrDialogs.message(TITLE, "Select the photos first.", "info")
        return
      end
      local turn = byLevel and "a turn that makes the photo level by the camera's own level"
          or "a turn where the photo is clearly crooked"
      local go = LrDialogs.confirm("Apply my style to " .. counted(#photos, "photo", "photos")
        .. "?", "Their develop settings are replaced: Auto, your usual changes, profile, lens "
        .. "corrections, " .. turn .. ", and Denoise for noisy photos. A photo that gets a turn "
        .. "loses the crop it had. Each photo's History panel can undo it.", "Apply", "Cancel")
      if go ~= "ok" then
        return
      end
      log("---- " .. #photos .. " photos, plugin " .. PLUGIN_VERSION
          .. (byLevel and ", by the camera's level" or ""))
      context:addCleanupHandler(Project.removeNote)
      Project.writeNote()
      local startedIn = moduleName()
      local progress = LrProgressScope { title = TITLE, functionContext = context }
      local answers, problem = askTool(photos, progress, byLevel)
      if not answers then
        log("no answers: " .. tostring(problem))
        progress:done()
        LrDialogs.message(TITLE, problem, "critical")
        return
      end
      local found = applyAll(catalog, photos, answers, progress)
      local denoised, again = 0, {} -- again: the photos that need another try
      for _, photo in ipairs(found.refused) do
        again[#again + 1] = photo
      end
      if #found.noisy > 0 and not progress:isCanceled() then
        local failed
        denoised, failed = denoiseAll(catalog, found.noisy, progress)
        for _, photo in ipairs(failed) do
          again[#again + 1] = photo
        end
        catalog:setSelectedPhotos(active, photos)
        if not isDevelop(startedIn) then
          LrApplicationView.switchToModule("library")
        end
      end
      if #again > 0 then
        catalog:setSelectedPhotos(again[1], again)
      end
      progress:done()
      local lines = summary(found, denoised, again)
      log(table.concat(lines, " "))
      LrDialogs.message(TITLE, table.concat(lines, "\n"), "info")
    end)
  end)
end

return { run = run }
