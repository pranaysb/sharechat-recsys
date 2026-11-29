"""
Build publication-grade Black & White Academic PDF with true rendered vector math
and distinct, vibrant blue hyperlinks with proper separation.
"""

import re
import io
import subprocess
from pathlib import Path
import markdown
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
md_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.md'
html_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.html'
pdf_file = root / 'solution_writeup' / 'SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf'

text = md_file.read_text(encoding='utf-8')

# Dictionary to hold rendered SVGs by placeholder token
math_tokens = {}

def normalize_math(expr):
    s = expr.strip()
    s = s.replace(r'\ge', r'\geq').replace(r'\le', r'\leq')
    s = s.replace(r'\lor', r'\vee').replace(r'\land', r'\wedge')
    s = s.replace(r'\_', '_')
    s = re.sub(r'\\text\{([^}]+)\}', r'\\mathrm{\1}', s)
    return s

def render_svg(expr, display=False):
    clean_expr = normalize_math(expr)
    fig = plt.figure(figsize=(0.01, 0.01), dpi=300)
    fontsize = 9.0 if not display else 11.0
    try:
        fig.text(0, 0, f'${clean_expr}$', fontsize=fontsize)
        buf = io.BytesIO()
        fig.savefig(buf, format='svg', bbox_inches='tight', pad_inches=0.01, transparent=True)
        plt.close(fig)
        svg = buf.getvalue().decode('utf-8')
        svg = re.sub(r'<\?xml.*?\?>', '', svg)
        svg = re.sub(r'<!DOCTYPE.*?>', '', svg)
        svg = " ".join(svg.split())
        
        if display:
            return f'<div class="math-display">{svg}</div>'
        else:
            return f'<span class="math-inline">{svg}</span>'
    except Exception as e:
        plt.close(fig)
        safe = expr.replace('<', '&lt;').replace('>', '&gt;')
        if display:
            return f'<div class="math-display"><i>{safe}</i></div>'
        else:
            return f'<span class="math-inline"><i>{safe}</i></span>'

# Step 1: Replace display math ($$...$$) with tokens
def repl_display(m):
    key = f"XXDISPTOKEN{len(math_tokens)}XX"
    math_tokens[key] = render_svg(m.group(1), display=True)
    return f"\n\n{key}\n\n"

t_step1 = re.sub(r'\$\$(.*?)\$\$', repl_display, text, flags=re.DOTALL)

# Step 2: Replace inline math ($...$) with tokens
def repl_inline(m):
    key = f"XXINLINETOKEN{len(math_tokens)}XX"
    math_tokens[key] = render_svg(m.group(1), display=False)
    return key

t_step2 = re.sub(r'\$([^$\n]+)\$', repl_inline, t_step1)

# Step 3: Markdown conversion with tables and code blocks
html_body = markdown.markdown(t_step2, extensions=['tables', 'fenced_code'])

# Step 4: Substitute tokens with rendered vector SVGs
for k, v in math_tokens.items():
    html_body = html_body.replace(k, v)

# Ensure Section 6 starts cleanly on Page 4 alongside Section 7 (no split paragraphs)
html_body = html_body.replace(
    '<h3>6. Submission Clarification &amp; Compliant Evaluation Designation</h3>',
    '<div style="page-break-before: always;"></div>\n<h3>6. Submission Clarification &amp; Compliant Evaluation Designation</h3>'
)

# Step 5: Full academic HTML wrapper with strictly monochrome body and vibrant blue hyperlinks
html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ShareChat RecSys Challenge 2026 - Technical Report</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
    @bottom-center {{
      content: "- " counter(page) " -";
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 8.5pt;
      color: #000000;
    }}
  }}
  
  /* Strictly Monochrome Academic Typography */
  body {{
    font-family: "Times New Roman", Times, "Nimbus Roman No9 L", Georgia, serif;
    line-height: 1.33;
    color: #000000;
    background-color: #ffffff;
    max-width: 820px;
    margin: 0 auto;
    padding: 0;
    font-size: 8.8pt;
    text-align: justify;
  }}
  
  /* Title & Author Block */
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
  
  p:first-of-type {{
    text-align: center;
    font-size: 8pt;
    margin-bottom: 12px;
    line-height: 1.35;
  }}
  
  /* Headings */
  h3 {{
    font-size: 9.8pt;
    font-weight: bold;
    color: #000000;
    border-bottom: 0.75pt solid #000000;
    padding-bottom: 2px;
    margin-top: 10px;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    page-break-after: avoid;
  }}
  
  h4 {{
    font-size: 9.0pt;
    font-weight: bold;
    font-style: italic;
    color: #000000;
    margin-top: 7px;
    margin-bottom: 2px;
    page-break-after: avoid;
  }}
  
  p, li {{
    color: #000000;
    margin-bottom: 3.2px;
  }}
  
  ul, ol {{
    padding-left: 18px;
    margin-top: 2px;
    margin-bottom: 4px;
    page-break-inside: avoid;
  }}
  
  /* Academic Booktabs Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0;
    font-size: 7.8pt;
    line-height: 1.22;
    border-top: 1.4pt solid #000000;     /* \\toprule */
    border-bottom: 1.4pt solid #000000;  /* \\bottomrule */
  }}
  
  thead {{
    display: table-header-group;
  }}
  
  tr {{
    page-break-inside: avoid;
  }}
  
  th, td {{
    border: none;
    padding: 2.8px 4.5px;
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
  
  /* Math SVG Containers */
  .math-inline {{
    display: inline-block;
    vertical-align: -2px;
    line-height: 1;
  }}
  .math-inline svg {{
    vertical-align: middle;
    height: 1.02em;
    width: auto;
  }}
  .math-display {{
    text-align: center;
    margin: 5px 0;
  }}
  .math-display svg {{
    height: 1.5em;
    width: auto;
  }}
  
  /* Quotes & Listings */
  blockquote {{
    border-left: 1.5pt solid #000000;
    padding: 3px 7px;
    margin: 5px 0;
    background-color: #fcfcfc;
    color: #000000;
    font-size: 8.2pt;
    font-style: italic;
    page-break-inside: avoid;
  }}
  
  code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 7.6pt;
    color: #000000;
    background-color: #f6f6f6;
    padding: 0.5px 2.5px;
    border: 0.5pt solid #888888;
    border-radius: 1px;
  }}
  
  pre {{
    background-color: #fafafa;
    color: #000000;
    padding: 4px 7px;
    border: 0.6pt solid #000000;
    border-radius: 1px;
    overflow-x: auto;
    font-family: "Courier New", Courier, monospace;
    font-size: 7.0pt;
    line-height: 1.22;
    margin: 4px 0;
    page-break-inside: avoid;
  }}
  
  pre code {{
    background-color: transparent;
    color: inherit;
    padding: 0;
    border: none;
    font-size: 7.0pt;
  }}
  
  hr {{
    border: none;
    border-top: 0.5pt solid #000000;
    margin: 7px 0;
  }}
  
  /* Distinct, vibrant blue links with clear separation and underline */
  a {{
    color: #1a56db;
    text-decoration: underline;
    text-underline-offset: 2.5px;
    font-weight: 600;
    margin: 0 1px;
    word-break: break-all;
  }}
  a:hover {{
    color: #0b3294;
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

html_file.write_text(html_template, encoding='utf-8')
print(f"Generated HTML with Blue Links and Vector Math: {html_file}")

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
    print(f"✓ Successfully generated Black & White Academic PDF with Blue Hyperlinks: {pdf_file} ({pdf_file.stat().st_size} bytes)")
else:
    print(f"Chrome PDF generation failed: {res.stderr}")
