"""
Generate publication-grade PDF from solution writeup markdown.
Uses Python markdown + Google Chrome headless with offline styling.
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
<title>ShareChat RecSys Challenge 2026 - Solution Writeup</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 15mm 14mm;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.55;
    color: #1e293b;
    background-color: #ffffff;
    max-width: 900px;
    margin: 0 auto;
    padding: 10px;
    font-size: 11pt;
  }}
  
  /* Executive Header */
  h1 {{
    font-size: 20pt;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
    margin-top: 0;
  }}
  h2 {{
    font-size: 13.5pt;
    font-weight: 600;
    color: #1d4ed8;
    margin-top: 0;
    margin-bottom: 12px;
    letter-spacing: -0.01em;
  }}
  h3 {{
    font-size: 12.5pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 4px;
    margin-top: 20px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 11pt;
    font-weight: 600;
    color: #334155;
    margin-top: 12px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  
  p, li {{
    color: #334155;
    margin-bottom: 6px;
  }}
  
  ul, ol {{
    padding-left: 20px;
    margin-top: 4px;
    margin-bottom: 8px;
  }}
  
  /* High-Impact Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 9pt;
    page-break-inside: avoid;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background-color: #f1f5f9;
    font-weight: 700;
    color: #0f172a;
    font-size: 9pt;
  }}
  tr:nth-child(even) {{
    background-color: #f8fafc;
  }}
  
  /* Executive Callouts / Blockquotes */
  blockquote {{
    border-left: 4px solid #2563eb;
    padding: 8px 12px;
    margin: 12px 0;
    background-color: #eff6ff;
    color: #1e40af;
    font-size: 10pt;
    border-radius: 0 5px 5px 0;
    page-break-inside: avoid;
  }}
  
  /* Code & Syntax */
  code {{
    background-color: #f1f5f9;
    padding: 2px 4px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    font-size: 8.5pt;
    color: #0f766e;
    border: 1px solid #e2e8f0;
  }}
  pre {{
    background-color: #0f172a;
    color: #f8fafc;
    padding: 10px 12px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 8pt;
    line-height: 1.4;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  pre code {{
    background-color: transparent;
    color: inherit;
    padding: 0;
    border: none;
    font-size: 8pt;
  }}
  
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 16px 0;
  }}
  
  a {{
    color: #2563eb;
    text-decoration: none;
    font-weight: 500;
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
