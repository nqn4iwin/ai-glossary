from pathlib import Path

import markdown
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AI Glossary")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/")
def index(request: Request):
    terms = sorted(path.stem for path in (BASE_DIR / "terms").glob("*.md"))
    return templates.TemplateResponse(request=request, name="index.html", context={"terms": terms})


@app.get("/terms/{term}")
def term_page(request: Request, term: str):
    path = next((path for path in (BASE_DIR / "terms").glob("*.md") if path.stem == term), None)
    if path is None:
        raise HTTPException(status_code=404, detail="Term not found")
    content = markdown.markdown(
        path.read_text(encoding="utf-8"),
        extensions=["toc", "attr_list"],
        extension_configs={"toc": {"toc_depth": "2-6", "title": "목차"}},
    )
    return templates.TemplateResponse(
        request=request, name="term.html", context={"term": term, "content": content}
    )
