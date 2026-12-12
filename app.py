"""Serve an offline review of the held-out model predictions."""
import argparse
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

from data import DOWNLOADS, RUN

STYLE = """
:root{color-scheme:light dark;font:16px/1.55 system-ui,sans-serif;--accent:#167777}
*{box-sizing:border-box}body{margin:0;background:Canvas;color:CanvasText}
main{max-width:68rem;margin:auto;padding:3rem clamp(1rem,4vw,3rem)}
header{border-bottom:1px solid GrayText;padding-bottom:1rem;margin-bottom:2rem}
h1{font-size:clamp(1.9rem,4vw,3rem);line-height:1.13;margin:.35rem 0}
h2{font-size:1.45rem;margin:.15rem 0 .65rem}
p{margin:.45rem 0 1rem}nav{display:flex;gap:1.25rem;flex-wrap:wrap}
a{color:LinkText}a[aria-current]{font-weight:700}section{margin-top:1.2rem}
.grid{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:2rem}
figure{margin:0;background:color-mix(in srgb,CanvasText 6%,Canvas);padding:1rem;border-radius:.5rem}
figure img{display:block;width:100%;height:24rem;object-fit:contain}
figcaption{margin-top:.65rem} .metrics{width:100%;border-collapse:collapse}
.metrics th,.metrics td{padding:.55rem;text-align:left;border-bottom:1px solid GrayText}
form{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
input,button{font:inherit;padding:.35rem .55rem}button{cursor:pointer}
dd{margin:0 0 .7rem;font-weight:600}dt{color:GrayText}
canvas{display:block;width:100%;height:230px}
@media(max-width:690px){main{padding-top:1.5rem}.grid{grid-template-columns:1fr}figure img{height:19rem}}
"""


def page(title, active, body):
    nav = "".join(
        f'<a href="/{route}" {"aria-current=page" if route == active else ""}>{label}</a>'
        for route, label in (("vision", "Surface inspection"), ("turbine", "Turbine forecast"))
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · Industrial Inspection Monitor</title><style>{STYLE}</style></head>
<body><main><header><h1>Industrial Inspection Monitor</h1>
<p>Review surface defect scores and compare turbine energy forecasts with recorded measurements.</p>
<nav aria-label="Workflows">{nav}</nav></header>{body}</main></body></html>"""


def picker(route, selected, count):
    previous, following = max(1, selected - 1), min(count, selected + 1)
    return f"""<form action="/{route}">
<label for="sample">Record</label><input id="sample" name="sample" type="number" min="1" max="{count}"
value="{selected}" required><span>of {count:,}</span><button type="submit">Show</button>
<a href="/{route}?sample={previous}">Previous</a><a href="/{route}?sample={following}">Next</a>
</form>"""


def vision_page(results, index):
    predictions = results["predictions"]
    row = predictions[index - 1]
    fold = results["folds"][row["fold"] - 1]
    missed = next((i for i, case in enumerate(predictions, 1) if case["defect"] and not case["flag"]), None)
    example = f'<a href="/vision?sample={missed}">View a missed defect</a>' if missed else ""
    actual = "Defect labeled" if row["defect"] else "No defect labeled"
    decision = "Flagged for review" if row["flag"] else "Below review threshold"
    table = "".join(f'<tr><th scope="row">{label}</th><td>{fold["model"][key]:.3f}</td>'
                    f'<td>{fold["baseline"][key]:.3f}</td></tr>'
                    for key, label in (("average_precision", "Average precision"),
                                       ("precision", "Precision"), ("recall", "Recall")))
    return page("Surface inspection", "vision", f"""
<h2>Surface inspection</h2>{picker("vision", index, len(predictions))}
<section class="grid"><figure><img src="/image?sample={index}" alt="Held-out production surface">
<figcaption>{escape(row["image"])}</figcaption></figure>
<div><dl><dt>Decision</dt><dd>{decision}</dd><dt>Model score / review threshold</dt>
<dd>{row["score"]:.3f} / {fold["threshold"]:.3f}</dd><dt>Dataset label</dt><dd>{actual}</dd></dl>
<h3>Held-out fold {row["fold"]}</h3><p>{fold["test_images"]} images · {fold["test_defects"]} defects</p>
<table class="metrics"><thead><tr><th>Metric</th><th>Model</th><th>Baseline</th></tr></thead>
<tbody>{table}</tbody></table><p>{example}</p></div></section>""")


def turbine_page(results, index):
    predictions = results["predictions"]
    row = predictions[index - 1]
    year = results["by_year"][str(row["year"])]
    worst = max(range(len(predictions)), key=lambda i: abs(predictions[i]["forecast"] - predictions[i]["actual"]))
    window = [r for r in predictions[max(0, index - 17):index] if r["year"] == row["year"]]
    series = json.dumps([[r["actual"], r["forecast"]] for r in window])
    return page("Turbine forecast", "turbine", f"""
<h2>Next recorded energy yield</h2>{picker("turbine", index, len(predictions))}
<section class="grid"><figure>
<canvas id="trend" role="img" aria-label="Recent actual and forecast energy yields in MWh">
Actual {row["actual"]:.2f} MWh. Forecast {row["forecast"]:.2f} MWh.</canvas>
<figcaption>Recent records in {row["year"]}. Solid: actual. Dashed: model.</figcaption></figure>
<div><dl><dt>Year / record</dt><dd>{row["year"]} / {row["row"]:,}</dd>
<dt>Forecast / actual</dt><dd>{row["forecast"]:.2f} / {row["actual"]:.2f} MWh</dd>
<dt>Last recorded yield</dt><dd>{row["previous"]:.2f} MWh</dd></dl>
<h3>{row["year"]} held-out errors</h3><p>{year["count"]:,} forecasts</p>
<table class="metrics"><thead><tr><th>Metric</th><th>Model</th><th>Baseline</th></tr></thead>
<tbody><tr><th scope="row">MAE</th><td>{year["model"]["mae_mwh"]:.2f}</td><td>{year["baseline"]["mae_mwh"]:.2f}</td></tr>
<tr><th scope="row">RMSE</th><td>{year["model"]["rmse_mwh"]:.2f}</td><td>{year["baseline"]["rmse_mwh"]:.2f}</td></tr>
</tbody></table><p><a href="/turbine?sample={worst + 1}">View the largest forecast error</a></p></div></section>
<script>
const series = {series};
const chart = document.getElementById("trend");
function draw() {{
  const width = chart.clientWidth, height = chart.clientHeight, scale = window.devicePixelRatio || 1;
  chart.width = width * scale; chart.height = height * scale;
  const ctx = chart.getContext("2d"); ctx.scale(scale, scale);
  const low = Math.min(...series.flat()) - 2, high = Math.max(...series.flat()) + 2;
  const left = 48, right = width - 12, top = 18, bottom = height - 22;
  ctx.font = "12px system-ui"; ctx.fillStyle = getComputedStyle(document.body).color;
  const y = value => bottom - (value - low) * (bottom - top) / (high - low);
  for (let i = 0; i <= 4; i++) {{
    const value = low + (high - low) * i / 4;
    ctx.fillText(value.toFixed(0), 6, y(value) + 4);
    ctx.strokeStyle = "GrayText"; ctx.lineWidth = .4;
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
  }}
  for (let column = 0; column < 2; column++) {{
    ctx.lineWidth = 2.5; ctx.strokeStyle = column ? "#bf7433" : "#168887";
    ctx.setLineDash(column ? [6, 4] : []); ctx.beginPath();
    series.forEach((record, i) => {{
      const x = series.length === 1 ? (left + right) / 2 : left + i * (right - left) / (series.length - 1);
      if (i === 0) ctx.moveTo(x, y(record[column])); else ctx.lineTo(x, y(record[column]));
      if (series.length === 1) {{ctx.moveTo(x - 3, y(record[column])); ctx.lineTo(x + 3, y(record[column]));}}
    }});
    ctx.stroke();
  }}
}}
window.addEventListener("resize", draw); draw();
</script>""")


def handler_for(results):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            route = request.path.removeprefix("/") or "vision"
            if route not in {"vision", "turbine", "image"}:
                self.send_error(404)
                return
            records = results["turbine" if route == "turbine" else "vision"]
            try:
                default = "17" if route == "turbine" else "1"
                index = int(parse_qs(request.query).get("sample", [default])[0])
            except ValueError:
                self.send_error(400, "Record must be a number")
                return
            if not 1 <= index <= len(records["predictions"]):
                self.send_error(404, "Record is out of range")
                return
            if route == "image":
                with ZipFile(DOWNLOADS / "vision.zip") as archive:
                    content = archive.read(records["predictions"][index - 1]["image"])
                mime = "image/jpeg"
            else:
                render = turbine_page if route == "turbine" else vision_page
                content = render(records, index).encode()
                mime = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        results = json.loads((RUN / "results.json").read_text())
    except FileNotFoundError:
        parser.exit(1, "Run train.py before opening the review app.\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(results)) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
