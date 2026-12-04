"""Infrastructure of the EC2 proof of concept (eposs-cloud-runner).

data/machines_poc.csv lists the 4 VM types of the PoC with their on-demand
Linux prices in eu-central-1 (USD/hour, AWS Pricing API, November 2026). Its
bandwidth column is the nominal "up to" network bandwidth; the PoC's
ProfiledPredictor uses measured S3 transfer models instead.
"""
import os

from scheduler.infrastructure import Infrastructure
from scheduler.provider import FakeProvider, FakeVMType

MACHINES_POC_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "machines_poc.csv")

# Instances per type (M_j^type): the size of the pre-created worker pool.
POC_CAPS = {"c5.large": 3, "c6a.xlarge": 3, "m6i.xlarge": 3, "c7i.2xlarge": 2}

# vCPU quota of the account in eu-central-1 (not binding with the caps).
POC_VCPU_LIMIT = 1280


def load_poc_infrastructure(csvfile=MACHINES_POC_CSV, caps=None, vcpu_limit=POC_VCPU_LIMIT):
    """Infrastructure with the PoC's VM types and explicit instance caps.

    caps: {type name: max instances}; types not in caps are left out.
    """
    caps = POC_CAPS if caps is None else caps
    provider = FakeProvider(None)
    provider.set_vcpu_limit(vcpu_limit)
    vm_types = []
    with open(csvfile) as f:
        f.readline()
        for line in f:
            if not line.strip():
                continue
            cost, cores, name, memory, family, bw = line.strip().split(",")
            if name not in caps:
                continue
            vmt = FakeVMType(name, family, provider, int(cores), 0, float(memory), "",
                             float(cost)/3600.0, float(bw))
            vmt.max_instances = int(caps[name])
            vm_types.append(vmt)
    missing = set(caps) - {v.name for v in vm_types}
    if missing:
        raise ValueError(f"VM types not in {csvfile}: {sorted(missing)}")
    return Infrastructure(vm_types)
