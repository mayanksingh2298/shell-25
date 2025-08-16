[local]
run frontend:
cd frontend
export VITE_API_BASE=http://localhost:8000 && npm run dev -- --host 0.0.0.0

run backend:
export AZURE_OPENAI_API_KEY=<secret key> && python server.py


[prod]
run frontend:
cd frontend
1. set namecheap A record to IP
2. use the nginx 
3. export VITE_API_BASE=https://bobtheblender.fit/api && npm run dev -- --host 0.0.0.0

run backend:
export AZURE_OPENAI_API_KEY=<secret key> && python server.py