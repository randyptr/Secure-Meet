from pathlib import Path

from src.config import DATA_DIR


def export_markdown_to_pdf(markdown_text, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 800px; margin: 40px auto; padding: 20px; line-height: 1.6; }}
h1 {{ border-bottom: 2px solid #333; }}
h2 {{ border-bottom: 1px solid #ddd; }}
pre {{ background: #f5f5f5; padding: 10px; border-radius: 5px; }}
code {{ background: #f0f0f0; padding: 2px 5px; border-radius: 3px; }}
blockquote {{ border-left: 3px solid #007aff; margin: 0; padding-left: 15px; color: #555; }}
</style></head><body>
{markdown_to_html(markdown_text)}
</body></html>"""
    output_path.with_suffix(".html").write_text(html)
    return str(output_path.with_suffix(".html"))


def markdown_to_html(text):
    lines = text.split("\n")
    out = []
    in_code = False
    for line in lines:
        if line.startswith("```"):
            in_code = not in_code
            out.append("</pre>" if not in_code else "<pre>")
            continue
        if in_code:
            out.append(line)
            continue
        if line.startswith("# "):
            out.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("### "):
            out.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("- "):
            out.append(f"<li>{line[2:]}</li>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{line[2:]}</blockquote>")
        elif line.startswith("**") and "**" in line[2:]:
            bold_content = line.split("**")[1]
            rest = line.split("**", 2)[-1] if line.count("**") >= 2 else ""
            out.append(f"<p><strong>{bold_content}</strong>{rest}</p>")
        elif line.strip():
            out.append(f"<p>{line}</p>")
        else:
            out.append("<br>")
    return "\n".join(out)
