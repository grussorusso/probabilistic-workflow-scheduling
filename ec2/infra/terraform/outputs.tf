output "region" {
  value = var.region
}

output "availability_zone" {
  value = local.availability_zone
}

output "bucket" {
  description = "S3 bucket for datasets, plans, intermediate outputs and run logs."
  value       = aws_s3_bucket.data.bucket
}

output "ecr_repository_urls" {
  value = { for k, r in aws_ecr_repository.tasks : k => r.repository_url }
}

output "coordinator" {
  value = {
    id         = aws_instance.coordinator.id
    private_ip = aws_instance.coordinator.private_ip
    public_ip  = aws_instance.coordinator.public_ip
  }
}

output "workers" {
  description = "Worker pool, keyed by VM id (<type>-<index>). Public IPs change at every start; use private IPs inside the VPC."
  value = {
    for k, w in aws_instance.worker : k => {
      id         = w.id
      type       = w.instance_type
      index      = local.workers[k].index
      private_ip = w.private_ip
    }
  }
}

output "pool_vcpus" {
  description = "Total vCPUs of the pool if all workers run at once (must fit the on-demand vCPU quota)."
  value       = sum(concat([0], [for k, w in local.workers : data.aws_ec2_instance_type.worker[w.type].default_vcpus]))
}

output "worker_types" {
  description = "Characteristics of the worker types (for machines_poc.csv)."
  value = {
    for t, d in data.aws_ec2_instance_type.worker : t => {
      vcpus               = d.default_vcpus
      memory_mib          = d.memory_size
      network             = d.network_performance
      processor           = join("/", d.supported_architectures)
      sustained_clock_ghz = d.sustained_clock_speed
    }
  }
}

output "image_prefix" {
  description = "Prefix of short image names in plans (EPOSS_IMAGE_PREFIX)."
  value       = local.image_prefix
}

output "code_uri" {
  description = "Where scripts/deploy-code.sh publishes the runner."
  value       = "s3://${aws_s3_bucket.data.bucket}/code/"
}
