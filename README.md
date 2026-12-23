# AI Glossary

AI 용어의 정의와 이름의 유래를 기술적 맥락별로 정리하는 사전.

## 프로젝트 방향

- 단어 하나당 독립 페이지 하나를 제공한다.
- 일반적인 사전적 정의와 기술적 맥락별 정의, 이름의 유래, 사용 예시, 근거 자료 링크를 제공한다.
- 영어 용어를 제목으로 사용하며 설명은 한국어로 작성한다.
- FastAPI와 Jinja2 기반 서버 렌더링을 사용한다. 검색어 파싱도 Python으로 구현한다.
- 초기 화면은 기본 HTML과 CSS로 구성하며 콘텐츠는 Markdown으로 관리한다.
- 수식은 브라우저의 MathML로 표시하고 라이트·다크 모드는 운영체제의 색상 설정을 따른다.
- 단어 문서에는 `[TOC]`로 상단 목차를 생성하며 Markdown 제목에 번호와 섹션 ID를 지정한다.
- 논문과 공식 문서, 교재를 바탕으로 정의와 유래를 검증한다.
- 사전적 정의는 국립국어원 사전 등 공신력 있는 국어사전을 우선 참고한다. 적절한 한국어 대응어가 없으면 신뢰할 수 있는 영영사전의 정의를 번역하고 번역임을 명시한다.

## 실행

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn main:app --reload
```

브라우저에서 http://127.0.0.1:8000 에 접속한다.

## Cloudflare 배포

현재 공개 사이트는 `build.py`에서 FastAPI의 페이지 렌더링 로직을 사용해 완성된 HTML을 `dist/`에 생성하고 Cloudflare Workers Static Assets로 제공한다. 검색 기능을 추가할 때 Python Workers 실행 환경을 연결할 예정이다.

Cloudflare Workers 프로젝트 `ai-glossary`를 GitHub `main` 브랜치에 연결하고 Deploy command를 `npx wrangler deploy`로 지정한다. `wrangler.jsonc`가 Python 의존성 설치 및 HTML 빌드를 실행한다. Build command는 비워 둔다.

로컬에서 배포용 파일을 확인하려면 가상환경에 의존성을 설치한 뒤 다음 명령을 실행한다.

```powershell
.venv\Scripts\python build.py
```

## 구성

- `main.py`: FastAPI 애플리케이션
- `templates/`: Jinja2 HTML 템플릿
- `static/`: CSS
- `terms/`: Markdown 용어 콘텐츠
- `docs/TERM_TEMPLATE.md`: 공통 용어 작성 템플릿

## 용어 추가

[`docs/TERM_TEMPLATE.md`](docs/TERM_TEMPLATE.md)의 형식을 복사해 `terms/`에 영문 소문자 파일명으로 저장한다. 모든 용어 문서는 사전적 정의, 명칭의 유래, 기술적 맥락 순서로 구성한다.

## 현재 기능

- `/`: 단어 목록
- `/terms/temperature`: Temperature 상세 페이지

## 예정 기능

- `/search?q=...`: Python 기반 용어 및 기술적 맥락 검색
- 기술적 맥락별 검색 키워드와 결과 링크
- 추가 용어: Horizontal
