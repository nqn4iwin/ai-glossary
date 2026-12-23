from shutil import copytree

from fastapi import Request

from main import BASE_DIR, app, index, term_page


def build():
    output = BASE_DIR / "dist"
    (output / "terms").mkdir(parents=True, exist_ok=True)
    copytree(BASE_DIR / "static", output / "static", dirs_exist_ok=True)

    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "router": app.router,
        "scheme": "http",
        "server": ("localhost", 8000),
        "root_path": "",
    })
    homepage = index(request)
    expected_terms = {f"{term}.html" for term in homepage.context["terms"]}
    for page in (output / "terms").glob("*.html"):
        if page.name not in expected_terms:
            raise RuntimeError(f"Stale generated page: {page}. Build in a clean checkout.")
    (output / "index.html").write_bytes(homepage.body)

    for term in homepage.context["terms"]:
        page = term_page(request, term)
        (output / "terms" / f"{term}.html").write_bytes(page.body)


if __name__ == "__main__":
    build()
