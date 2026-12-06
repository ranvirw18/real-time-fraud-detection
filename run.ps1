.\.venv\Scripts\Activate.ps1
docker start fraud-mysql
uvicorn src.api.main:app --reload