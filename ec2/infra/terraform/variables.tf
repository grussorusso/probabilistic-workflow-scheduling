variable "project" {
  description = "Project name, used in resource names and in the Project tag (the pool scripts and IAM conditions rely on it)."
  type        = string
  default     = "eposs-poc"
}

variable "campaign" {
  description = "Campaign label, applied as the Campaign tag (e.g. dev, track-a, track-b)."
  type        = string
  default     = "dev"
}

variable "region" {
  description = "AWS region. eu-central-1 has a 1280 vCPU on-demand quota on our account; us-east-1 is ~12% cheaper but only has 32 vCPUs."
  type        = string
  default     = "eu-central-1"
}

variable "availability_zone" {
  description = "Single AZ hosting everything. If null, the first AZ (alphabetically) offering all worker types and the coordinator type is used."
  type        = string
  default     = null
}

variable "vpc_cidr" {
  description = "CIDR of the dedicated VPC."
  type        = string
  default     = "10.42.0.0/16"
}

variable "worker_pool" {
  description = "Worker pool: number of instances per EC2 type. Must match the M_j^type caps given to the scheduler."
  type        = map(number)
  default = {
    "c5.large"    = 3
    "c6a.xlarge"  = 3
    "m6i.xlarge"  = 3
    "c7i.2xlarge" = 2
  }

  validation {
    condition     = alltrue([for n in values(var.worker_pool) : n >= 0 && floor(n) == n])
    error_message = "Instance counts must be non-negative integers."
  }
}

variable "coordinator_instance_type" {
  description = "Instance type of the coordinator (not measured; a small burstable type is fine)."
  type        = string
  default     = "t3.small"
}

variable "ami_id" {
  description = "AMI for coordinator and workers. If null, the latest Amazon Linux 2023 x86_64 AMI is used (pinned after creation; see lifecycle.ignore_changes)."
  type        = string
  default     = null
}

variable "worker_root_volume_gb" {
  description = "Root gp3 volume size for workers (Docker images + local work dir)."
  type        = number
  default     = 16
}

variable "coordinator_root_volume_gb" {
  description = "Root gp3 volume size for the coordinator."
  type        = number
  default     = 12
}

variable "stop_workers_after_provisioning" {
  description = "If true, each worker powers itself off at the end of its first-boot provisioning, so the pool starts out stopped."
  type        = bool
  default     = true
}

variable "ssh_public_key_path" {
  description = "Path to an SSH public key to install on all instances. If null, no key pair is created and access is via SSM Session Manager only."
  type        = string
  default     = null
}

variable "ssh_allowed_cidrs" {
  description = "CIDRs allowed to SSH into the instances (e.g. [\"203.0.113.7/32\"]). Empty = no SSH ingress."
  type        = list(string)
  default     = []
}

variable "s3_force_destroy" {
  description = "Allow `terraform destroy` to delete the bucket even if it contains objects (results!). Keep false unless you have copied the results elsewhere."
  type        = bool
  default     = false
}

variable "intermediate_expiration_days" {
  description = "Objects under intermediate/ in the bucket expire after this many days."
  type        = number
  default     = 7
}

variable "ecr_repositories" {
  description = "ECR repositories to create for task images."
  type        = list(string)
  default     = ["testtask", "synthtask", "mltask"]
}

variable "budget_alert_emails" {
  description = "Email addresses notified by the AWS Budgets alarm. Empty = no budget is created."
  type        = list(string)
  default     = []
}

variable "budget_limit_usd" {
  description = "Budget limit in USD."
  type        = number
  default     = 150
}

variable "budget_time_unit" {
  description = "Budget period: MONTHLY, QUARTERLY or ANNUALLY."
  type        = string
  default     = "MONTHLY"
}

variable "budget_filter_by_project_tag" {
  description = "If true, the budget only counts costs tagged Project=<project>. This requires Project to be an active cost allocation tag (see activate_cost_allocation_tag); otherwise the budget sees $0. If false, the budget counts all costs of the account (safe, but includes unrelated spending)."
  type        = bool
  default     = false
}

variable "activate_cost_allocation_tag" {
  description = "Activate Project as a cost allocation tag. It only works once the tag appears in billing data (about 24 h after the first tagged resource) and from the management account if the account is in an AWS Organization."
  type        = bool
  default     = false
}
