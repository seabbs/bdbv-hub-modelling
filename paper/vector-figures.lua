-- Use a figure's vector copy in the PDF.
--
-- The pipeline writes each figure as a 300 dpi PNG, which the HTML shows,
-- and as a PDF beside it (`paperpipe.outputs.write_figures`). In a PDF
-- build an image whose PNG has a PDF beside it is swapped for the PDF,
-- so the paper's figures stay sharp at any zoom. Other images are left
-- as they are.

local function exists(path)
  local file = io.open(path, "r")
  if file == nil then
    return false
  end
  file:close()
  return true
end

function Image(img)
  if not (FORMAT:match("latex") or FORMAT:match("pdf")) then
    return nil
  end
  local vector, swapped = img.src:gsub("%.png$", ".pdf")
  if swapped == 1 and exists(vector) then
    img.src = vector
    return img
  end
  return nil
end
