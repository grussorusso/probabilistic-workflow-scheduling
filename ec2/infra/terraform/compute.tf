# Coordinator (always the same private IP) and the worker pool.
#
# Workers are provisioned by cloud-init on first boot and then power
# themselves off (stop_workers_after_provisioning), so the pool exists but
# costs only its EBS volumes until a batch starts it (scripts/pool.sh, later
# the coordinator).

data "aws_ami" "al2023" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["al2023-ami-2023.*-kernel-*-x86_64"]
  }
  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

data "aws_ec2_instance_type" "worker" {
  for_each      = var.worker_pool
  instance_type = each.key
}

locals {
  ami_id = var.ami_id != null ? var.ami_id : data.aws_ami.al2023.id

  # "c5.large" = 3  ->  "c5.large-0", "c5.large-1", "c5.large-2"
  workers = merge([
    for type, count in var.worker_pool : {
      for i in range(count) : "${type}-${i}" => { type = type, index = i }
    }
  ]...)

  key_name = var.ssh_public_key_path == null ? null : aws_key_pair.operator[0].key_name
}

resource "aws_key_pair" "operator" {
  count      = var.ssh_public_key_path == null ? 0 : 1
  key_name   = "${var.project}-operator"
  public_key = file(pathexpand(var.ssh_public_key_path))
}

resource "aws_instance" "coordinator" {
  ami                    = local.ami_id
  instance_type          = var.coordinator_instance_type
  subnet_id              = aws_subnet.main.id
  private_ip             = local.coordinator_private_ip
  vpc_security_group_ids = [aws_security_group.cluster.id]
  iam_instance_profile   = aws_iam_instance_profile.coordinator.name
  key_name               = local.key_name

  user_data = templatefile("${path.module}/templates/coordinator-cloud-init.sh.tftpl", {
    project      = var.project
    region       = var.region
    bucket       = aws_s3_bucket.data.bucket
    image_prefix = local.image_prefix
    runner_setup = local.runner_setup
  })

  credit_specification {
    cpu_credits = "standard" # no surprise charges for burst usage
  }

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2 # containers can reach IMDS
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.coordinator_root_volume_gb
    encrypted             = true
    delete_on_termination = true
    tags                  = { Name = "${var.project}-coordinator-root" }
  }

  tags = {
    Name = "${var.project}-coordinator"
    Role = "coordinator"
  }

  lifecycle {
    # Do not replace the instance when a newer AMI is released or the
    # bootstrap script is edited; use `terraform apply -replace=...` for that.
    ignore_changes = [ami, user_data]
  }
}

resource "aws_instance" "worker" {
  for_each = local.workers

  ami                                  = local.ami_id
  instance_type                        = each.value.type
  subnet_id                            = aws_subnet.main.id
  vpc_security_group_ids               = [aws_security_group.cluster.id]
  iam_instance_profile                 = aws_iam_instance_profile.worker.name
  key_name                             = local.key_name
  instance_initiated_shutdown_behavior = "stop"

  user_data = templatefile("${path.module}/templates/worker-cloud-init.sh.tftpl", {
    project          = var.project
    region           = var.region
    bucket           = aws_s3_bucket.data.bucket
    vm_id            = each.key
    vm_type          = each.value.type
    vm_index         = each.value.index
    coordinator_host = local.coordinator_private_ip
    stop_when_done   = var.stop_workers_after_provisioning
    runner_setup     = local.runner_setup
  })

  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2 # task containers can reach IMDS for credentials
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.worker_root_volume_gb
    encrypted             = true
    delete_on_termination = true
    tags                  = { Name = "${var.project}-worker-${each.key}-root" }
  }

  tags = {
    Name    = "${var.project}-worker-${each.key}"
    Role    = "worker"
    VmId    = each.key
    VmType  = each.value.type
    VmIndex = tostring(each.value.index)
  }

  lifecycle {
    ignore_changes = [ami, user_data]
  }
}

locals {
  # Short image names in plans ("testtask") resolve to our ECR repositories.
  image_prefix = "${data.aws_caller_identity.current.account_id}.dkr.ecr.${var.region}.amazonaws.com/${var.project}/"

  # Shared by both bootstrap scripts: Python venv and code updater.
  runner_setup = templatefile("${path.module}/templates/runner-setup.sh.tftpl", {
    region = var.region
    bucket = aws_s3_bucket.data.bucket
  })
}
