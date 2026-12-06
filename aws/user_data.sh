#!/bin/bash
# EC2 user data used for the live ElasticSearch run (outputs/es_metrics.json).
# Rebuilds the data from the public sources, starts ElasticSearch 8.15.3
# single-node, evaluates, prints a report to the serial console, uploads it
# to a presigned S3 URL, then powers off. No IAM role needed.
# __CODE_URL__: presigned GET for the base64-encoded code tarball
# __REPORT_URL__: presigned PUT for the report
shutdown -h +45
exec > >(tee /var/log/es-run.log > /dev/console) 2>&1
finish() {
  { echo "=====RANKING====="; cat /opt/ranking.log; echo "=====ES_METRICS====="; cat /opt/es_metrics.json;
    echo "=====ES_ERR====="; tail -20 /opt/es_eval.err; } > /opt/report.txt 2>&1
  cat /opt/report.txt
  curl -s -X PUT -T /opt/report.txt "__REPORT_URL__"
  sleep 15; shutdown -h now
}
trap finish EXIT
ES_VER=8.15.3
dnf install -y -q python3-pip tar gzip >/dev/null 2>&1
mkdir -p /opt/data_raw/esci /opt/data_raw/rtr && cd /opt
curl -sfL "__CODE_URL__" | base64 -d > code.tgz && tar xzf code.tgz
G=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset
# Explicit PIDs: a bare `wait` also waits on the tee process substitution and hangs.
curl -sfL $G/shopping_queries_dataset_examples.parquet -o data_raw/esci/shopping_queries_dataset_examples.parquet & P1=$!
curl -sfL $G/shopping_queries_dataset_products.parquet -o data_raw/esci/shopping_queries_dataset_products.parquet & P2=$!
curl -sfL https://raw.githubusercontent.com/a-markova/renttherunway/main/renttherunway_final_data.json.gz -o data_raw/rtr/rtr.json.gz & P3=$!
(curl -sfL https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-$ES_VER-linux-x86_64.tar.gz | tar xz) & P4=$!
python3 -m pip install -q "elasticsearch>=8,<9" pandas pyarrow duckdb lightgbm scipy scikit-learn >/opt/pip.log 2>&1 & P5=$!
wait $P1 $P2 $P3 $P4 $P5
sha256sum data_raw/esci/*.parquet data_raw/rtr/rtr.json.gz
useradd -m es || true
chown -R es:es /opt/elasticsearch-$ES_VER
sysctl -w vm.max_map_count=262144 >/dev/null
sudo -u es env ES_JAVA_OPTS="-Xms2g -Xmx2g" /opt/elasticsearch-$ES_VER/bin/elasticsearch -d \
  -Ediscovery.type=single-node -Expack.security.enabled=false -Enetwork.host=127.0.0.1 > /opt/es_start.log 2>&1
cd /opt/fashion-search-recs/src
mkdir -p ../data ../outputs
python3 prepare_data.py > /opt/prepare.log 2>&1
python3 search_ranking.py > /opt/ranking.log 2>&1
for i in $(seq 1 60); do curl -s localhost:9200 >/dev/null && break; sleep 5; done
ES_URL=http://localhost:9200 python3 es_eval.py > /opt/es_metrics.json 2>/opt/es_eval.err
