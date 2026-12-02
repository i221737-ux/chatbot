# Host the chatbot on this laptop.
#   .\run_local.ps1            -> only you can use it: http://localhost:8000 (staff: /staff)
#   .\run_local.ps1 -Public    -> also gives a temporary public https URL via Cloudflare Tunnel
#                                 (needed for WhatsApp/Meta or testing from your phone)
param([switch]$Public)

Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
# WhatsApp keys (optional): put them in a file named .env as NAME=value lines; it is git-ignored.
if (Test-Path .env) {
    Get-Content .env | Where-Object { $_ -match '^\s*([A-Z_]+)=(.*)$' } | ForEach-Object {
        Set-Item -Path "env:$($Matches[1])" -Value $Matches[2]
    }
}

$server = Start-Process python -ArgumentList "app.py" -NoNewWindow -PassThru
Write-Host "Bot running: http://localhost:8000   Staff screen: http://localhost:8000/staff" -ForegroundColor Green
try {
    if ($Public) {
        Write-Host "Starting public tunnel; look for the https://....trycloudflare.com address below." -ForegroundColor Yellow
        Write-Host "WhatsApp webhook = that address + /whatsapp/webhook" -ForegroundColor Yellow
        cloudflared tunnel --url http://localhost:8000
    } else {
        Write-Host "Press Ctrl+C to stop."
        Wait-Process -Id $server.Id
    }
} finally {
    Stop-Process -Id $server.Id -ErrorAction SilentlyContinue
}
