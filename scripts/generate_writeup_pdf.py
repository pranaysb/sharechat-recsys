"""
Generate publication-grade Black & White Academic PDF from solution writeup markdown.
Uses Python markdown + Google Chrome headless with classic academic serif typography.
Tuned for exact 4-page academic layout.
"""

import subprocess
from pathlib import Path
import markdown

root = Path(__file__).resolve().parent.parent
md_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.md'
html_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.html'
pdf_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf'

text = md_file.read_text(encoding='utf-8')

# Convert markdown to html with tables and code highlighting
html_body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'codehilite'])

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ShareChat RecSys Challenge 2026 - Technical Report</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 13mm 14mm 13mm;
    @bottom-center {{
      content: "- " counter(page) " -";
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 8pt;
      color: #000000;
    }}
  }}
  
  /* Strictly Monochrome Academic Typography */
  body {{
    font-family: "Times New Roman", Times, "Nimbus Roman No9 L", Georgia, serif;
    line-height: 1.36;
    color: #000000;
    background-color: #ffffff;
    max-width: 840px;
    margin: 0 auto;
    padding: 0;
    font-size: 9pt;
    text-align: justify;
  }}
  
  /* Academic Title & Headings */
  h1 {{
    font-size: 15pt;
    font-weight: bold;
    text-align: center;
    color: #000000;
    margin-top: 0;
    margin-bottom: 2px;
    letter-spacing: -0.01em;
  }}
  
  h2 {{
    font-size: 10.5pt;
    font-weight: normal;
    text-align: center;
    color: #000000;
    margin-top: 0;
    margin-bottom: 8px;
    font-style: italic;
  }}
  
  /* Author & Metadata block below title */
  p:first-of-type {{
    text-align: center;
    font-size: 8pt;
    margin-bottom: 10px;
    line-height: 1.3;
  }}
  
  h3 {{
    font-size: 10pt;
    font-weight: bold;
    color: #000000;
    border-bottom: 0.75pt solid #000000;
    padding-bottom: 1.5px;
    margin-top: 12px;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    page-break-after: avoid;
  }}
  
  h4 {{
    font-size: 9pt;
    font-weight: bold;
    font-style: italic;
    color: #000000;
    margin-top: 8px;
    margin-bottom: 2px;
    page-break-after: avoid;
  }}
  
  p, li {{
    color: #000000;
    margin-bottom: 4px;
  }}
  
  ul, ol {{
    padding-left: 18px;
    margin-top: 2px;
    margin-bottom: 4px;
  }}
  
  /* Classic Academic Booktabs Tables (Zero Colors, Zero Vertical Lines) */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0;
    font-size: 7.8pt;
    line-height: 1.25;
    border-top: 1.2pt solid #000000;     /* \\toprule */
    border-bottom: 1.2pt solid #000000;  /* \\bottomrule */
  }}
  
  thead {{
    display: table-header-group;
  }}
  
  tr {{
    page-break-inside: avoid;
  }}
  
  th, td {{
    border: none;
    padding: 3px 5px;
    text-align: left;
    vertical-align: top;
    color: #000000;
  }}
  
  th {{
    border-bottom: 0.75pt solid #000000;  /* \\midrule */
    font-weight: bold;
    font-size: 7.8pt;
    background-color: transparent;
  }}
  
  /* Formal Academic Blockquote */
  blockquote {{
    border-left: 1.5pt solid #000000;
    padding: 4px 8px;
    margin: 6px 0;
    background-color: #fafafa;
    color: #000000;
    font-size: 8.5pt;
    font-style: italic;
    page-break-inside: avoid;
  }}
  
  /* Code & Monospace */
  code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 7.5pt;
    color: #000000;
    background-color: #f6f6f6;
    padding: 0.5px 2.5px;
    border: 0.5pt solid #999999;
    border-radius: 1px;
  }}
  
  pre {{
    background-color: #fafafa;
    color: #000000;
    padding: 5px 8px;
    border: 0.5pt solid #000000;
    border-radius: 1px;
    overflow-x: auto;
    font-family: "Courier New", Courier, monospace;
    font-size: 7.2pt;
    line-height: 1.25;
    margin: 6px 0;
    page-break-inside: avoid;
  }}
  
  pre code {{
    background-color: transparent;
    color: inherit;
    padding: 0;
    border: none;
    font-size: 7.2pt;
  }}
  
  hr {{
    border: none;
    border-top: 0.5pt solid #000000;
    margin: 8px 0;
  }}
  
  /* Academic Links (Black, Underlined) */
  a {{
    color: #000000;
    text-decoration: underline;
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

html_file.write_text(html_template, encoding='utf-8')
print(f"Generated Academic HTML: {html_file}")

chrome_bin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
cmd = [
    chrome_bin,
    "--headless",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_file}",
    str(html_file)
]

res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode == 0 and pdf_file.exists():
    print(f"✓ Successfully generated Black & White Academic PDF: {pdf_file} ({pdf_file.stat().st_size} bytes)")
else:
    print(f"Chrome PDF generation failed: {res.stderr}")
