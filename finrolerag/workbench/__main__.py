"""Launch the local FinRoleRAG workbench."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, help="包含项目语料的 data 目录（担保公告语料可选）")
    args = parser.parse_args()
    try:
        import uvicorn
        from .api import create_app
    except ModuleNotFoundError as exc:
        if exc.name in {"fastapi", "uvicorn"}:
            parser.exit(2, '请先安装工作台依赖：pip install -e ".[web]"\n')
        raise
    uvicorn.run(create_app(args.data_dir), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
