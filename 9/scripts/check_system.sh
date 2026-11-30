#!/usr/bin/env bash
set -u
set -o pipefail
export LC_ALL=C
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

check() {
  local name="$1" rc=0
  shift
  printf '\n[%s]\n' "$name"
  "$@" || rc=$?
  printf 'exit_code=%s\n' "$rc"
}

printf 'inspection_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
check 'Operating system' cat /etc/os-release
check 'Kernel and architecture' uname -srmo
if [[ -d /sys/firmware/efi ]]; then
  printf 'boot_mode=UEFI\n'
else
  printf 'boot_mode=non-UEFI or unavailable\n'
fi
check 'CPU' lscpu
check 'RAM' free -m
check 'Disk available to project' df -hT /srv
check 'Block devices' lsblk -e 7 -o NAME,TYPE,SIZE,FSTYPE,MOUNTPOINTS
check 'NVIDIA driver and GPU list' nvidia-smi
check 'GPU model and device memory' nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
check 'GPU topology' nvidia-smi topo -m
check 'NVLink status' nvidia-smi nvlink --status
check 'CUDA Toolkit compiler' nvcc --version
check 'Python default' python3 --version
check 'Python 3.10' python3.10 --version
check 'Python 3.11' python3.11 --version
check 'Git' git --version
check 'Docker CLI' docker --version
check 'Docker service state' systemctl is-active docker
check 'SSH service state' systemctl is-active ssh
check 'SSH socket state' systemctl is-active ssh.socket
check 'SSH configuration validation' sshd -t
check 'TCP listeners' ss -lnt
if command -v ufw >/dev/null; then
  check 'UFW state' ufw status verbose
fi
if command -v nft >/dev/null; then
  check 'nftables table names' nft list tables
fi
if command -v iptables >/dev/null; then
  check 'iptables input rules' iptables -S INPUT
fi
check 'DNS resolution' getent ahosts archive.ubuntu.com
check 'Ubuntu HTTPS connectivity' curl -q -fsSL --connect-timeout 7 --max-time 15 -o /dev/null -w 'http_status=%{http_code}\n' https://archive.ubuntu.com/ubuntu/
check 'PyTorch HTTPS connectivity' curl -q -fsSL --connect-timeout 7 --max-time 15 -o /dev/null -w 'http_status=%{http_code}\n' https://download.pytorch.org/whl/
