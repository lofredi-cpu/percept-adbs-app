import multiprocessing, sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--selftest" in sys.argv:
        from percept_app.selftest import run
        run()
    else:
        from percept_app.server import main
        main()
