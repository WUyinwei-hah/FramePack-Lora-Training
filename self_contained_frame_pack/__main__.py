"""
Main entry point for self-contained frame_pack module.
This allows running the module with `python -m self_contained_frame_pack.fpack_generate_video`.
"""

if __name__ == "__main__":
    # This will be imported if someone runs the module directly
    from .fpack_generate_video import main
    main()
