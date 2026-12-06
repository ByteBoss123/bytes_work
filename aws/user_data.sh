#!/bin/bash
# EC2 user data: run ElasticSearch 8 single-node, index the catalog, evaluate,
# print results to the serial console, then terminate. No IAM role needed:
# the bundle comes from a short-lived presigned S3 URL.
set -x
shutdown -h +60                       # hard stop after 60 minutes, whatever happens
exec > >(tee /var/log/es-run.log | logger -t es-run -s 2>/dev/console) 2>&1
BUNDLE_URL="__BUNDLE_URL__"
ES_VER=8.15.3
dnf install -y -q python3-pip tar gzip
cd /opt
curl -sL "$BUNDLE_URL" -o bundle.tgz && tar xzf bundle.tgz
curl -sL https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-$ES_VER-linux-x86_64.tar.gz | tar xz
useradd -m es || true
chown -R es:es /opt/elasticsearch-$ES_VER
sysctl -w vm.max_map_count=262144
sudo -u es env ES_JAVA_OPTS="-Xms2g -Xmx2g" /opt/elasticsearch-$ES_VER/bin/elasticsearch -d \
  -Ediscovery.type=single-node -Expack.security.enabled=false -Enetwork.host=127.0.0.1
for i in $(seq 1 60); do curl -s localhost:9200 >/dev/null && break; sleep 5; done
python3 -m pip install -q "elasticsearch>=8,<9" pandas pyarrow lightgbm scipy scikit-learn
cd /opt/fashion-search-recs/src
ES_URL=http://localhost:9200 python3 es_eval.py > /opt/es_metrics.json 2>/opt/es_eval.err
echo "=====ES_METRICS_BEGIN====="
cat /opt/es_metrics.json
echo "=====ES_METRICS_END====="
tail -5 /opt/es_eval.err
sleep 20
shutdown -h now
