Write-Host "Starting EduNova AI Backend Service (FastAPI)..." -ForegroundColor Green
Start-Process "python" -ArgumentList "-m", "uvicorn", "serving.app:app", "--reload", "--port", "8085" -NoNewWindow

Start-Sleep -Seconds 3

Write-Host "Starting EduNova AI Dashboard (Streamlit)..." -ForegroundColor Cyan
Start-Process "python" -ArgumentList "-m", "streamlit", "run", "ui/dashboard.py" -NoNewWindow

Write-Host "All services started! Press Ctrl+C to exit." -ForegroundColor Yellow
while ($true) { Start-Sleep -Seconds 1 }
