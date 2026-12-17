# Single-AZ network: one public subnet (instances get public IPs, so no NAT
# gateway is needed), an S3 gateway endpoint (free, keeps S3 traffic off the
# internet path), and one security group shared by coordinator and workers.

data "aws_ec2_instance_type_offerings" "per_type" {
  for_each      = toset(concat(keys(var.worker_pool), [var.coordinator_instance_type]))
  location_type = "availability-zone"

  filter {
    name   = "instance-type"
    values = [each.key]
  }
}

locals {
  # AZs where every required instance type is offered.
  candidate_azs = sort(tolist(setintersection(
    [for o in data.aws_ec2_instance_type_offerings.per_type : toset(o.locations)]...
  )))
  availability_zone = var.availability_zone != null ? var.availability_zone : try(local.candidate_azs[0], null)

  subnet_cidr = cidrsubnet(var.vpc_cidr, 8, 0)
  # Fixed address, so workers can be configured with it before the coordinator exists.
  coordinator_private_ip = cidrhost(local.subnet_cidr, 10)
}

resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "${var.project}-vpc" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.project}-igw" }
}

resource "aws_subnet" "main" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = local.subnet_cidr
  availability_zone       = local.availability_zone
  map_public_ip_on_launch = true

  tags = { Name = "${var.project}-subnet-${coalesce(local.availability_zone, "none")}" }

  lifecycle {
    precondition {
      condition     = local.availability_zone != null && contains(local.candidate_azs, coalesce(local.availability_zone, "none"))
      error_message = "No usable AZ: the chosen AZ must offer all worker types and the coordinator type. Candidates: ${join(", ", local.candidate_azs)}."
    }
  }
}

resource "aws_route_table" "main" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }

  tags = { Name = "${var.project}-rt" }
}

resource "aws_route_table_association" "main" {
  subnet_id      = aws_subnet.main.id
  route_table_id = aws_route_table.main.id
}

resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.main.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.main.id]

  tags = { Name = "${var.project}-s3-endpoint" }
}

resource "aws_security_group" "cluster" {
  name        = "${var.project}-cluster"
  description = "Coordinator and workers of the EPOSS PoC"
  vpc_id      = aws_vpc.main.id

  tags = { Name = "${var.project}-cluster" }
}

# All traffic between members of the group (coordinator <-> workers).
resource "aws_vpc_security_group_ingress_rule" "intra_cluster" {
  security_group_id            = aws_security_group.cluster.id
  referenced_security_group_id = aws_security_group.cluster.id
  ip_protocol                  = "-1"
  description                  = "Intra-cluster traffic"
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  for_each          = toset(var.ssh_allowed_cidrs)
  security_group_id = aws_security_group.cluster.id
  cidr_ipv4         = each.value
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
  description       = "SSH from operator"
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.cluster.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
  description       = "All outbound traffic"
}
