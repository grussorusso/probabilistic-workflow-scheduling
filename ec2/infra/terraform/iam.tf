# Instance roles.
#  - workers: read/write the bucket, pull from ECR, SSM Session Manager.
#  - coordinator: the same, plus start/stop of the worker pool (only
#    instances tagged Project=<project> and Role=worker).

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "bucket_rw" {
  statement {
    sid       = "ListBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [aws_s3_bucket.data.arn]
  }
  statement {
    sid = "ObjectsRW"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
      "s3:ListMultipartUploadParts",
    ]
    resources = ["${aws_s3_bucket.data.arn}/*"]
  }
}

data "aws_iam_policy_document" "pool_control" {
  statement {
    sid       = "Describe"
    actions   = ["ec2:DescribeInstances", "ec2:DescribeInstanceStatus", "ec2:DescribeTags"]
    resources = ["*"]
  }
  statement {
    sid       = "StartStopWorkers"
    actions   = ["ec2:StartInstances", "ec2:StopInstances"]
    resources = ["arn:aws:ec2:${var.region}:${data.aws_caller_identity.current.account_id}:instance/*"]
    condition {
      test     = "StringEquals"
      variable = "aws:ResourceTag/Project"
      values   = [var.project]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:ResourceTag/Role"
      values   = ["worker"]
    }
  }
}

locals {
  common_managed_policies = [
    "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly",
  ]
}

# --- worker ---------------------------------------------------------------

resource "aws_iam_role" "worker" {
  name               = "${var.project}-worker"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy_attachment" "worker_managed" {
  for_each   = toset(local.common_managed_policies)
  role       = aws_iam_role.worker.name
  policy_arn = each.value
}

resource "aws_iam_role_policy" "worker_bucket" {
  name   = "bucket-rw"
  role   = aws_iam_role.worker.id
  policy = data.aws_iam_policy_document.bucket_rw.json
}

resource "aws_iam_instance_profile" "worker" {
  name = "${var.project}-worker"
  role = aws_iam_role.worker.name
}

# --- coordinator ----------------------------------------------------------

resource "aws_iam_role" "coordinator" {
  name               = "${var.project}-coordinator"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy_attachment" "coordinator_managed" {
  for_each   = toset(local.common_managed_policies)
  role       = aws_iam_role.coordinator.name
  policy_arn = each.value
}

resource "aws_iam_role_policy" "coordinator_bucket" {
  name   = "bucket-rw"
  role   = aws_iam_role.coordinator.id
  policy = data.aws_iam_policy_document.bucket_rw.json
}

resource "aws_iam_role_policy" "coordinator_pool" {
  name   = "pool-control"
  role   = aws_iam_role.coordinator.id
  policy = data.aws_iam_policy_document.pool_control.json
}

resource "aws_iam_instance_profile" "coordinator" {
  name = "${var.project}-coordinator"
  role = aws_iam_role.coordinator.name
}
