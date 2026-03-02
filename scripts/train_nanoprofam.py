import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.nanoprofam.train import main


if __name__ == "__main__":
    main()

