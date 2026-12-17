terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # State is kept locally (single operator). To share it, copy
  # backend.tf.example to backend.tf and run `terraform init -migrate-state`.
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project   = var.project
      Campaign  = var.campaign
      ManagedBy = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}
