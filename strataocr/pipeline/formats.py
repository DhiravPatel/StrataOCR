"""Export format names and file extensions (spec v2 §21). Dependency-free, so the CLI can build its parser cheaply."""

FORMATS = ("json", "txt", "best_txt", "md", "csv", "html", "table_csv", "alto", "hocr")
# File extension per format (API Content-Disposition, CLI --format output names).
EXTENSIONS = {"json": "json", "txt": "txt", "best_txt": "best.txt", "md": "md", "csv": "csv", "html": "html",
              "table_csv": "csv", "alto": "alto.xml", "hocr": "hocr.html"}
