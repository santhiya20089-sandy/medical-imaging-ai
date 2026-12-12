# AWS Deployment Guide

Architecture: **S3** (DICOM storage) -> **Lambda** (preprocess to PNG) -> **EC2 GPU** (FastAPI + model) -> clinicians.

> Prototype guide. For real patient data, get a signed AWS **BAA**, use only HIPAA-eligible services, and have compliance review your setup. Values in `<angle brackets>` are yours to fill in.

## 1. S3 bucket (DICOM storage)
1. Create bucket `<your-bucket>` in your region.
2. Keep **Block all public access** ON.
3. Enable **default encryption** (SSE-KMS) and **versioning**.
4. Add a lifecycle rule: move objects to **S3 Intelligent-Tiering**.
5. Enable **server access logging** (audit trail).
6. Use prefixes: `raw/` (uploads), `processed/` (PNG output), `models/`.

## 2. Lambda preprocessing (container image)
1. Create an ECR repository `medimg-preprocess`.
2. Build and push (on a computer with Docker and the AWS CLI):
   ```bash
   docker build -f lambda.Dockerfile -t medimg-preprocess .
   aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
   docker tag medimg-preprocess:latest <account>.dkr.ecr.<region>.amazonaws.com/medimg-preprocess:latest
   docker push <account>.dkr.ecr.<region>.amazonaws.com/medimg-preprocess:latest
   ```
3. Create a Lambda function **from container image**. Set memory to 1024+ MB and timeout to 60 s.
4. Give its role least-privilege access: `s3:GetObject` on `raw/*`, `s3:PutObject` on `processed/*`, plus KMS encrypt/decrypt.
5. Add an S3 trigger: event **ObjectCreated**, prefix `raw/`, suffix `.dcm`.

## 3. EC2 GPU server (FastAPI + model)
1. Launch **g4dn.xlarge** from the *Deep Learning Base GPU AMI (Ubuntu)*.
2. Security group: allow only your IP (or a load balancer) on the app port. Never open it to the world.
3. Attach an IAM role with read access to `models/*` (and `processed/*` if the API reads from S3).
4. SSH in, then run: `bash ec2_setup.sh <your-github-repo-url>`
5. Copy trained weights: `aws s3 cp s3://<your-bucket>/models/classifier.pth /opt/medimg/`, then `docker restart medimg`.
6. Test: `curl http://localhost:8000/health`

## 4. HTTPS and access control
- Put an **Application Load Balancer** with an ACM certificate in front of EC2 (TLS in transit).
- Add authentication (e.g. Amazon Cognito) before exposing `/predict`.
- Change `allow_origins=["*"]` in `app.py` to your real domain.

## 5. Audit logging and compliance
- Enable **CloudTrail** (API activity) and **CloudWatch Logs** (ship `audit.log` with the CloudWatch agent).
- The app logs only image hashes, never patient identifiers.
- Encrypt everywhere: S3 (KMS), EBS volumes, TLS on the wire.
- De-identify DICOM before use. The Lambda outputs PNG, which drops header data.

## 6. Cost tips
- Stop the EC2 instance when not in use (GPU instances bill hourly).
- Use a spot instance for training.
- Note: AWS Elastic Inference is discontinued; use a small GPU instance (G4dn) or SageMaker endpoints instead.
