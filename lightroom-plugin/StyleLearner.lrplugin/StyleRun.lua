--[[ Applies your style to the selected photos. Both menu items use this:
ApplyStyle.lua straightens by the tool's guess, ApplyStyleByLevel.lua by the camera's level.

The tool on this PC reads the photos and answers with the settings. Then, for each photo:
the settings that come before Auto (profile, lens corrections, masking, a turn),
Lightroom's own Auto, and your usual changes on top of Auto. Noisy photos also get
Denoise and a colour label. Each step is a history step of the photo, so it can be undone.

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
local DENOISE_WAIT = 180 -- seconds for one photo; Denoise takes a few
local READY_WAIT = 30 -- seconds for Develop to open a photo before Denoise can be switched on
local LIMITS = { Exposure2012 = 5 }
local PLUGIN_VERSION = "0.6" -- the same as VERSION in Info.lua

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

-- Plain values of a table, for the log.
local function values(value)
  if type(value) ~= "table" then
    return tostring(value)
  end
  local parts = {}
  for key, item in pairs(value) do
    parts[#parts + 1] = tostring(key) .. "=" .. (type(item) == "table" and describe(item)
                                                 or tostring(item))
  end
  table.sort(parts)
  return "{" .. table.concat(parts, " ") .. "}"
end

local function try(what, action)
  local ok, problem = LrTasks.pcall(action)
  if not ok then
    log(what .. " FAILED: " .. tostring(problem))
  end
  return ok
end

local function write(catalog, name, action)
  return try(name, function()
    catalog:withWriteAccessDo(name, action, { timeout = 120 })
  end)
end

local function limited(key, value)
  local limit = LIMITS[key] or 100
  return math.max(-limit, math.min(limit, value))
end

local function askTool(photos, progress, byLevel)
  local temp = LrPathUtils.getStandardFilePath("temp")
  local listing = LrPathUtils.child(temp, "style-learner-photos.txt")
  local answerPath = LrPathUtils.child(temp, "style-learner-answer.json")
  local file = io.open(listing, "w")
  for _, photo in ipairs(photos) do
    file:write(photo:getRawMetadata("path"), "\n")
  end
  file:close()
  if LrFileUtils.exists(answerPath) then
    LrFileUtils.delete(answerPath)
  end
  progress:setCaption("Reading " .. #photos .. " photos (about a second each)")
  local runner = LrPathUtils.child(_PLUGIN.path, "run.cmd")
  -- Windows needs the whole command in one more pair of quotes.
  local command = '""' .. runner .. '" "' .. listing .. '" "' .. answerPath .. '"'
      .. (byLevel and " camera-level" or "") .. '"'
  local code = LrTasks.execute(command)
  log("the tool finished with code " .. tostring(code))
  if not LrFileUtils.exists(answerPath) then
    return nil, "The tool gave no answer. Is the project still in " .. PROJECT .. "?"
  end
  local answer = Json.decode(LrFileUtils.readFile(answerPath))
  if answer.problem and answer.problem ~= "" then
    return nil, answer.problem
  end
  return answer.photos
end

local function applyOne(catalog, photo, answer, number)
  local before = {}
  for key, value in pairs(answer.before or {}) do
    before[key] = value
  end
  write(catalog, "My style: settings", function()
    photo:applyDevelopSettings(before, "My style", false)
  end)
  write(catalog, "Auto", function()
    photo:applyDevelopSettings({ AutoTone = true }, "Auto Settings", true)
  end)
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
    write(catalog, "My usual changes", function()
      photo:applyDevelopSettings(changed, "My usual changes", false)
    end)
    local after = photo:getDevelopSettings()
    local seenAfter = {}
    for key in pairs(changed) do
      seenAfter[#seenAfter + 1] = key .. "=" .. tostring(after[key])
    end
    log("photo " .. number .. ": after my changes " .. table.concat(seenAfter, " "))
  end
  if answer.label and answer.label ~= "" then
    write(catalog, "Label", function()
      photo:setRawMetadata("label", answer.label)
    end)
  end
  if number == 1 then
    log("photo 1 settings now: " .. describe(photo:getDevelopSettings()))
  end
end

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

-- Denoise as when you tick it in the Detail panel: Lightroom runs it there at once.
-- Develop must have opened the photo first, or Lightroom refuses (seen with a large DNG).
local function denoiseOne(catalog, item)
  local photo, number = item.photo, item.number
  catalog:setSelectedPhotos(photo, {})
  LrTasks.sleep(1.5) -- the panel may still show the photo before it
  local waited = 1.5
  while waited < READY_WAIT do
    LrTasks.sleep(0.5)
    waited = waited + 0.5
    local state = enhanceTable()
    if state and state.denoiseEnabled then
      break
    end
  end
  log("photo " .. number .. ": ready after " .. waited .. " s, " .. enhanceState())
  if not isRun(photo) then
    local started = false
    for attempt = 1, 3 do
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
  try("changeDenoiseAmount", function()
    LrDevelopController.changeDenoiseAmount(item.amount.value)
  end)
  LrTasks.sleep(2)
  local filter = filterOf(photo)
  local right = filter ~= nil and filter.CompressedSettings == item.amount.digest
  log("photo " .. number .. ": amount " .. item.amount.value .. " kept: " .. tostring(right)
      .. ", " .. enhanceState())
  return right
end

local function denoiseAll(catalog, noisy, progress)
  if #noisy == 0 then
    return 0
  end
  local shown = catalog:getTargetPhotos()
  LrApplicationView.switchToModule("develop")
  LrTasks.sleep(2)
  local done = 0
  for count, item in ipairs(noisy) do
    if progress:isCanceled() then
      break
    end
    progress:setCaption("Denoise in Develop: photo " .. count .. " of " .. #noisy)
    if denoiseOne(catalog, item) then
      done = done + 1
    end
  end
  catalog:setSelectedPhotos(shown[1], shown)
  LrApplicationView.switchToModule("library")
  return done
end

-- byLevel: straighten by the camera's own level, for a shoot where you want that.
local function run(byLevel)
  LrTasks.startAsyncTask(function()
    LrFunctionContext.callWithContext("Apply my style", function(context)
      LrDialogs.attachErrorDialogToFunctionContext(context)
      local catalog = LrApplication.activeCatalog()
      local photos = catalog:getTargetPhotos()
      -- With nothing selected, Lightroom gives every photo in the filmstrip instead, and
      -- that would replace hand edits. getTargetPhoto is nil then.
      if #photos == 0 or catalog:getTargetPhoto() == nil then
        log("nothing selected (" .. #photos .. " in the filmstrip), stopped")
        LrDialogs.message("Apply my style", "Select the photos first.", "info")
        return
      end
      local turn = byLevel and "a turn that makes the photo level by the camera's own level"
          or "a turn where the photo is clearly crooked"
      local go = LrDialogs.confirm("Apply my style to " .. #photos .. " photos?",
        "Their develop settings are replaced: Auto, your usual changes, profile, lens "
        .. "corrections, " .. turn .. ", and Denoise for noisy "
        .. "photos. Each photo's History panel can undo it.", "Apply", "Cancel")
      if go ~= "ok" then
        return
      end
      log("---- " .. #photos .. " photos, plugin " .. PLUGIN_VERSION
          .. (byLevel and ", by the camera's level" or ""))
      local progress = LrProgressScope { title = "Apply my style", functionContext = context }
      local answers, problem = askTool(photos, progress, byLevel)
      if not answers then
        progress:done()
        LrDialogs.message("Apply my style", problem, "critical")
        return
      end
      local styled, skipped, noisy, reasons, noLevel = 0, 0, {}, {}, 0
      for number, photo in ipairs(photos) do
        if progress:isCanceled() then
          break
        end
        progress:setPortionComplete(number - 1, #photos)
        progress:setCaption("Applying to photo " .. number .. " of " .. #photos)
        local answer = answers[number]
        if not answer or (answer.skip and answer.skip ~= "") then
          skipped = skipped + 1
          local why = answer and answer.skip or "no answer"
          reasons[why] = (reasons[why] or 0) + 1
        else
          applyOne(catalog, photo, answer, number)
          styled = styled + 1
          if answer.turned_by == "no level" then
            noLevel = noLevel + 1
          end
          if answer.denoise and answer.amount then
            noisy[#noisy + 1] = { photo = photo, amount = answer.amount, number = number }
          end
        end
      end
      local denoised = denoiseAll(catalog, noisy, progress)
      progress:done()
      local lines = { styled .. " photos have your style." }
      if noLevel > 0 then
        lines[#lines + 1] = noLevel .. " of them have no usable level from the camera, so "
            .. "the tool straightened them by its own guess."
      end
      if #noisy > 0 then
        lines[#lines + 1] = denoised .. " of " .. #noisy .. " noisy photos are denoised."
      end
      for why, count in pairs(reasons) do
        lines[#lines + 1] = count .. " left alone: " .. why
      end
      log(table.concat(lines, " "))
      LrDialogs.message("Apply my style", table.concat(lines, "\n"), "info")
    end)
  end)
end

return { run = run }
