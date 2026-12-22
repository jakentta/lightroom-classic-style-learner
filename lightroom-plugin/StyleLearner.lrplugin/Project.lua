--[[ Where the project is, and the log that every part of the plugin writes to. ]]

local LrPathUtils = import "LrPathUtils"

local folder = LrPathUtils.parent(LrPathUtils.parent(_PLUGIN.path))
local reports = LrPathUtils.child(folder, "reports")

local function log(text)
  local file = io.open(LrPathUtils.child(reports, "plugin-log.txt"), "a")
  if file then
    file:write(os.date("%Y-%m-%d %H:%M:%S "), text, "\n")
    file:close()
  end
end

return { folder = folder, reports = reports, log = log }
