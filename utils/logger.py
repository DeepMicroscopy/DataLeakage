
class Logger:
    @staticmethod
    def header(message: str):
        print("\n" + "=" * 60)
        print(message)
        print("=" * 60 + "\n")

    @staticmethod
    def section(message: str):
        print("\n" + "=" * 60)
        print(message)
        print("=" * 60)

    @staticmethod
    def subsection(message: str):
        print(f"\n{message}")

    @staticmethod
    def step(step_num: int, total: int, message: str):
        print(f"\n[{step_num}/{total}] {message}...")

    @staticmethod
    def success(message: str = "Complete"):
        print(f"[OK] {message}")

    @staticmethod
    def error(message: str):
        print(f"[ERROR] {message}")

    @staticmethod
    def warning(message: str):
        print(f"[WARNING] {message}")

    @staticmethod
    def info(message: str):
        print(f"[INFO] {message}")

    @staticmethod
    def result(key: str, value, width: int = 30):
        print(f"{key:<{width}} : {value}")

    @staticmethod
    def summary(title: str, data: dict, width: int = 80):
        print("\n" + "=" * width)
        print(title)
        print("=" * width)
        for key, value in data.items():
            print(f"{key}: {value}")
        print("=" * width)

    @staticmethod
    def progress(message: str):
        print(message, end="", flush=True)

    @staticmethod
    def print(message: str = ""):
        print(message)

    @staticmethod
    def newline():
        print()


logger = Logger()
