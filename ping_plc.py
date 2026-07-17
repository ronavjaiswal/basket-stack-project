import subprocess
import platform
import time

IP = "10.138.12.2"

# Windows uses -n, Linux/macOS use -c
count_flag = "-n" if platform.system().lower() == "windows" else "-c"

while True:
    result = subprocess.run(
        ["ping", count_flag, "1", IP],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if result.returncode == 0:
        print(f"[OK] {IP} is reachable")
    else:
        print(f"[FAIL] {IP} is not reachable")

    time.sleep(1)