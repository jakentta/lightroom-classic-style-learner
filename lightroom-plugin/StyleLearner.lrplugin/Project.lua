--[[ Where the project is, the log that every part of the plugin writes to, and the note that
photos are being styled right now. ]]

local LrDialogs = import "LrDialogs"
local LrFileUtils = import "LrFileUtils"
local LrPathUtils = import "LrPathUtils"

local folder = LrPathUtils.parent(LrPathUtils.parent(_PLUGIN.path))
local reports = LrPathUtils.child(folder, "reports")
local note = LrPathUtils.child(LrPathUtils.getStandardFilePath("temp"), "style-learner-busy.txt")
local OLD = 30 * 60 -- seconds; an older note is from a run that was cut off

local function log(text)
  local file = io.open(LrPathUtils.child(reports, "plugin-log.txt"), "a")
  if file then
    file:write(os.date("%Y-%m-%d %H:%M:%S "), text, "\n")
    file:close()
  end
end

-- Written again with every photo, so that it does not get old while a run goes on.
local function writeNote()
  local file = io.open(note, "w")
  if file then
    file:write(tostring(os.time()))
    file:close()
  end
end

local function removeNote()
  if LrFileUtils.exists(note) then
    LrFileUtils.delete(note)
  end
end

-- Two runs at once would open their photos in Develop in turns and disturb each other. True
-- if one is still at work and you want to let it finish.
local function mustWait(title)
  local since = LrFileUtils.exists(note) and tonumber(LrFileUtils.readFile(note))
  if not since or os.time() - since > OLD then
    return false
  end
  local answer = LrDialogs.confirm(title, "The plugin is still giving other photos your style. "
    .. "Let that finish first. The bar at the top left shows how far it is.", "OK",
    "Start anyway")
  log("another run is still at work: " .. (answer == "ok" and "waits" or "starts anyway"))
  return answer == "ok"
end

return { folder = folder, reports = reports, log = log, writeNote = writeNote,
         removeNote = removeNote, mustWait = mustWait }
