--[[ What the Plug-in Manager shows for this plugin: when the tool last learned, and the
button to learn again. ]]

local LrFileUtils = import "LrFileUtils"
local LrPathUtils = import "LrPathUtils"

local Learn = require "Learn"
local Project = require "Project"

local function lastLearned()
  local note = LrPathUtils.child(Project.reports, "last-learned.txt")
  if LrFileUtils.exists(note) then
    return LrFileUtils.readFile(note)
  end
  return "It is not known when the tool last learned."
end

local function sections(f)
  return {
    {
      title = "My style",
      f:row {
        f:static_text { title = lastLearned(), width_in_chars = 80, height_in_lines = 4 },
      },
      f:row {
        f:static_text {
          title = "The style does not change by itself. This button learns from the\n"
              .. "photos you edited since then.",
          width_in_chars = 80,
          height_in_lines = 2,
        },
      },
      f:row {
        f:push_button {
          title = "Learn from my newest edits...",
          action = function() Learn.ask(true) end,
        },
      },
    },
  }
end

return { sectionsForTopOfDialog = sections }
