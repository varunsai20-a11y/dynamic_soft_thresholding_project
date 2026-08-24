from fastapi import FastAPI

app = FastAPI()


@app.get("/")
async def root():
    return {"status": "ok", "message": "Dynamic Soft Thresholding API"}


@app.get("/health")
async def health():
    return {"status": "healthy"}
