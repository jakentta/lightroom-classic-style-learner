--[[ The Style Learner plugin for Lightroom Classic.

Add it once with File > Plug-in Manager > Add, and choose this folder. ]]

return {
  LrSdkVersion = 14.0,
  LrSdkMinimumVersion = 13.0,
  LrToolkitIdentifier = "local.stylelearner",
  LrPluginName = "Style Learner",
  LrPluginInfoUrl = "",
  LrPluginInfoProvider = "Panel.lua",
  LrLibraryMenuItems = {
    { title = "Apply my style to selected photos", file = "ApplyStyle.lua" },
    { title = "Apply my style, straighten by the camera's level", file = "ApplyStyleByLevel.lua" },
    { title = "Learn from my newest edits", file = "LearnFromEdits.lua" },
  },
  LrExportMenuItems = {
    { title = "Apply my style to selected photos", file = "ApplyStyle.lua" },
    { title = "Apply my style, straighten by the camera's level", file = "ApplyStyleByLevel.lua" },
    { title = "Learn from my newest edits", file = "LearnFromEdits.lua" },
  },
  -- Raise this with every change, so the Plug-in Manager shows which one is loaded.
  VERSION = { major = 0, minor = 7, revision = 0, build = 0 },
}
