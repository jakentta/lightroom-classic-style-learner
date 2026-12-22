--[[ Reads JSON text into Lua tables. Only what the tool's answer needs: objects, lists,
text, numbers, true, false and null. Lists become tables counted from 1. ]]

local Json = {}

local escapes = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n",
                  r = "\r", t = "\t" }

local function utf8(code)
  if code < 0x80 then
    return string.char(code)
  elseif code < 0x800 then
    return string.char(0xC0 + math.floor(code / 0x40), 0x80 + code % 0x40)
  elseif code < 0x10000 then
    return string.char(0xE0 + math.floor(code / 0x1000), 0x80 + math.floor(code / 0x40) % 0x40,
                       0x80 + code % 0x40)
  end
  return string.char(0xF0 + math.floor(code / 0x40000), 0x80 + math.floor(code / 0x1000) % 0x40,
                     0x80 + math.floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
end

local function skip(text, at)
  local found = string.find(text, "[^ \t\r\n]", at)
  return found or #text + 1
end

local read

local function readString(text, at)
  local parts = {}
  local i = at + 1
  while true do
    local c = string.sub(text, i, i)
    if c == "" then
      error("JSON: text without its end")
    elseif c == '"' then
      return table.concat(parts), i + 1
    elseif c == "\\" then
      local e = string.sub(text, i + 1, i + 1)
      if e == "u" then
        local code = tonumber(string.sub(text, i + 2, i + 5), 16)
        i = i + 6
        if code and code >= 0xD800 and code < 0xDC00 and string.sub(text, i, i + 1) == "\\u" then
          local low = tonumber(string.sub(text, i + 2, i + 5), 16)
          code = 0x10000 + (code - 0xD800) * 0x400 + (low - 0xDC00)
          i = i + 6
        end
        parts[#parts + 1] = utf8(code or 63)
      else
        parts[#parts + 1] = escapes[e] or e
        i = i + 2
      end
    else
      local stop = string.find(text, '["\\]', i) or #text + 1
      parts[#parts + 1] = string.sub(text, i, stop - 1)
      i = stop
    end
  end
end

local function readList(text, at)
  local list = {}
  local count = 0 -- a null keeps its place, so the items after it do not move
  local i = skip(text, at + 1)
  if string.sub(text, i, i) == "]" then
    return list, i + 1
  end
  while true do
    local value
    value, i = read(text, i)
    count = count + 1
    list[count] = value
    i = skip(text, i)
    local c = string.sub(text, i, i)
    if c == "]" then
      return list, i + 1
    elseif c ~= "," then
      error("JSON: a list goes wrong at " .. i)
    end
    i = skip(text, i + 1)
  end
end

local function readObject(text, at)
  local object = {}
  local i = skip(text, at + 1)
  if string.sub(text, i, i) == "}" then
    return object, i + 1
  end
  while true do
    if string.sub(text, i, i) ~= '"' then
      error("JSON: a name is missing at " .. i)
    end
    local key
    key, i = readString(text, i)
    i = skip(text, i)
    if string.sub(text, i, i) ~= ":" then
      error("JSON: a colon is missing at " .. i)
    end
    local value
    value, i = read(text, skip(text, i + 1))
    object[key] = value
    i = skip(text, i)
    local c = string.sub(text, i, i)
    if c == "}" then
      return object, i + 1
    elseif c ~= "," then
      error("JSON: an object goes wrong at " .. i)
    end
    i = skip(text, i + 1)
  end
end

read = function(text, at)
  local i = skip(text, at)
  local c = string.sub(text, i, i)
  if c == "{" then
    return readObject(text, i)
  elseif c == "[" then
    return readList(text, i)
  elseif c == '"' then
    return readString(text, i)
  elseif string.sub(text, i, i + 3) == "true" then
    return true, i + 4
  elseif string.sub(text, i, i + 4) == "false" then
    return false, i + 5
  elseif string.sub(text, i, i + 3) == "null" then
    return nil, i + 4
  end
  local number = string.match(text, "^-?%d+%.?%d*[eE]?[-+]?%d*", i)
  if not number or number == "" then
    error("JSON: something unknown at " .. i)
  end
  return tonumber(number), i + #number
end

function Json.decode(text)
  local value = read(text, 1)
  return value
end

return Json
