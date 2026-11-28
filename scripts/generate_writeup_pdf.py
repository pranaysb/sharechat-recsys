"""
Generate publication-quality PDF from solution writeup markdown.
Uses Python markdown + Google Chrome headless.
"""

import subprocess
from pathlib import Path
import markdown

root = Path(__file__).resolve().parent.parent
md_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.md'
html_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.html'
pdf_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf'

text = md_file.read_text(encoding='utf-8')

# Convert markdown to html with tables and code highlighting extensions
html_body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'codehilite'])

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ShareChat RecSys Challenge 2026 - Solution Writeup</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 15mm 20mm 15mm;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.5;
    color: #1a202c;
    background-color: #ffffff;
    max-width: 900px;
    margin: 0 auto;
    padding: 20px;
    font-size: 13px;
  }}
  h1 {{
    font-size: 24px;
    color: #2b6cb0;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 8px;
    margin-top: 0;
  }}
  h2 {{
    font-size: 18px;
    color: #2d3748;
    margin-top: 15px;
    margin-bottom: 8px;
  }}
  h3 {{
    font-size: 15px;
    color: #4a5568;
    border-bottom: 1px solid #edf2f7;
    padding-bottom: 4px;
    margin-top: 18px;
  }}
  h4 {{
    font-size: 13px;
    color: #4a5568;
    margin-top: 12px;
  }}
  p, li {{
    color: #2d3748;
    margin-bottom: 6px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 11.5px;
  }}
  th, td {{
    border: 1px solid #cbd5e0;
    padding: 6px 10px;
    text-align: left;
  }}
  th {{
    background-color: #edf2f7;
    font-weight: 600;
    color: #2d3748;
  }}
  tr:nth-child(even) {{
    background-color: #f7fafc;
  }}
  blockquote {{
    border-left: 4px solid #3182ce;
    padding: 8px 14px;
    margin: 10px 0;
    background-color: #ebf8ff;
    color: #2b6cb0;
    font-size: 12.5px;
  }}
  code {{
    background-color: #edf2f7;
    padding: 2px 5px;
    border-radius: 4px;
    font-family: Menlo, Monaco, Consolas, "Courier New", monospace;
    font-size: 11.5px;
    color: #805ad5;
  }}
  pre {{
    background-color: #2d3748;
    color: #f7fafc;
    padding: 10px 14px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 11px;
    line-height: 1.4;
  }}
  pre code {{
    background-color: transparent;
    color: inherit;
    padding: 0;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 16px 0;
  }}
  a {{
    color: #3182ce;
    text-decoration: none;
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

html_file.write_text(html_template, encoding='utf-8')
print(f"Generated HTML: {html_file}")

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
    print(f"✓ Successfully generated publication-grade PDF: {pdf_file} ({pdf_file.stat().st_size} bytes)")
else:
    print(f"Chrome PDF generation failed: {res.stderr}")
