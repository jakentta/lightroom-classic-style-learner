--[[ Learns from your newest edits. The menu item and the button in the Plug-in Manager
both use this.

The catalogue may only be copied while Lightroom is closed, so the work is done by
learn.cmd in a window of its own. That asks Lightroom to close, as a click on the X does,
and goes on when it has closed. ]]

local LrDialogs = import "LrDialogs"
local LrPathUtils = import "LrPathUtils"
local LrTasks = import "LrTasks"

local Project = require "Project"

local TITLE = "Learn from my newest edits"

local function ask(inManager)
  LrTasks.startAsyncTask(function()
    if Project.mustWait(TITLE) then
      return
    end
    local text = "Lightroom will close, as when you click its X. A black window then does "
        .. "the work, mostly in a few minutes. It tells you when you can open Lightroom again, "
        .. "which is much sooner.\n\nLet exports and other work in Lightroom finish first."
    if inManager then
      text = text .. "\n\nAfter this, click Done in the Plug-in Manager. Lightroom cannot "
          .. "close before that."
    end
    if LrDialogs.confirm(TITLE .. "?", text, "Close Lightroom and learn", "Cancel") ~= "ok" then
      return
    end
    local runner = LrPathUtils.child(_PLUGIN.path, "learn.cmd")
    -- "start" gives it its own window, which stays when Lightroom closes.
    local code = LrTasks.execute('start "Style Learner" "' .. runner .. '"')
    Project.log("learning started, code " .. tostring(code))
    if code ~= 0 then
      LrDialogs.message(TITLE, "The tool could not be started. Is the project still in "
        .. Project.folder .. "?", "critical")
    end
  end)
end

return { ask = ask }
