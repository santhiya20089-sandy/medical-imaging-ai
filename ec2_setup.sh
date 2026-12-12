#!/usr/bin/env bash
# Run on a GPU EC2 instance (g4dn.xlarge) launched from an AWS Deep Learning Base GPU AMI (Ubuntu),
# which already has Docker + NVIDIA drivers. Usage: bash ec2_setup.sh <git-repo-url>
set -euo pipefail
REPO_URL="${1:?Usage: bash ec2_setup.sh <git-repo-url>}"

sudo mkdir -p /opt/medimg
sudo chown "$USER" /opt/medimg
git clone "$REPO_URL" /opt/medimg/src
cd /opt/medimg/src
docker build -t medimg .

# Put trained weights in /opt/medimg/ (copy from S3: aws s3 cp s3://<models-bucket>/classifier.pth /opt/medimg/)
touch /opt/medimg/audit.log
docker run -d --name medimg --restart unless-stopped --gpus all -p 8000:8000 \
  -v /opt/medimg/audit.log:/app/audit.log \
  $( [ -f /opt/medimg/classifier.pth ] && echo "-v /opt/medimg/classifier.pth:/app/classifier.pth" ) \
  medimg

echo "Running. Health check: curl http://localhost:8000/health"
