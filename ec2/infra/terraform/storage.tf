# S3 bucket for datasets, intermediate task outputs, plans and run logs, and
# ECR repositories for task images.
#
# Bucket layout (by convention, enforced by the coordinator/agent):
#   datasets/        input datasets (e.g. the HIGGS subsample)
#   plans/           frozen plan.json files
#   intermediate/    task outputs exchanged between VMs (expire automatically)
#   runs/<run_id>/   per-run logs and metrics (kept)

resource "aws_s3_bucket" "data" {
  bucket        = "${var.project}-${data.aws_caller_identity.current.account_id}-${var.region}"
  force_destroy = var.s3_force_destroy
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "data" {
  bucket = aws_s3_bucket.data.id

  rule {
    id     = "expire-intermediate"
    status = "Enabled"
    filter {
      prefix = "intermediate/"
    }
    expiration {
      days = var.intermediate_expiration_days
    }
  }

  rule {
    id     = "abort-incomplete-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

resource "aws_ecr_repository" "tasks" {
  for_each             = toset(var.ecr_repositories)
  name                 = "${var.project}/${each.key}"
  image_tag_mutability = "MUTABLE" # plans must reference images by digest
  force_delete         = true      # images can always be rebuilt

  image_scanning_configuration {
    scan_on_push = false
  }
}

resource "aws_ecr_lifecycle_policy" "tasks" {
  for_each   = aws_ecr_repository.tasks
  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 20 most recent images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 20
      }
      action = { type = "expire" }
    }]
  })
}
