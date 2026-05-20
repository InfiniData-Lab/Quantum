

Scidb

docker run -d -p 1239:1239 -p 8080:8080 -p 8083:8083 rvernica/scidb:19.11
 

Umbra

docker run -d   -v umbra-db:/var/db   -p 5484:5432   --ulimit nofile=1048576:1048576   --ulimit memlock=8388608:8388608   umbradb/umbra:latest

Psql

docker run -d --name postgres -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=password -e POSTGRES_DB=postgres -p 5432:5432 postgres:16

Sqlite and Duckdb have python wrappers



Run simulation
python simulation.py test

Plots
python analyze_db_benchmark.py results\final_box_pc_scidb_results.json final_scidb.jsonl