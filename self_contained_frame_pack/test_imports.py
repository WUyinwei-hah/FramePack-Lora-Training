#!/usr/bin/env python3
"""
Test script to verify that all imports work correctly in the self-contained frame_pack.
"""

def test_basic_imports():
    """Test basic imports from the self-contained package."""
    print("Testing basic imports...")
    
    try:
        # Test basic utility modules
        from . import utils
        from . import uni_pc_fm
        from . import wrapper
        from . import clip_vision
        from . import bucket_tools
        print("✓ Basic modules imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import basic modules: {e}")
        return False
    
    try:
        # Test k-diffusion module
        from . import k_diffusion_hunyuan
        print("✓ k_diffusion_hunyuan imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import k_diffusion_hunyuan: {e}")
        return False
    
    try:
        # Test framepack utils
        from . import framepack_utils
        print("✓ framepack_utils imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import framepack_utils: {e}")
        return False
    
    try:
        # Test hunyuan module
        from . import hunyuan
        print("✓ hunyuan imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import hunyuan: {e}")
        return False
    
    return True

def test_packed_models():
    """Test importing the packed model modules."""
    print("\nTesting packed model imports...")
    
    try:
        from . import hunyuan_video_packed
        print("✓ hunyuan_video_packed imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import hunyuan_video_packed: {e}")
        return False
    
    try:
        from . import hunyuan_video_packed_inference
        print("✓ hunyuan_video_packed_inference imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import hunyuan_video_packed_inference: {e}")
        return False
    
    try:
        from . import hunyuan_video_packed_fix
        print("✓ hunyuan_video_packed_fix imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import hunyuan_video_packed_fix: {e}")
        return False
    
    return True

def test_dependencies():
    """Test importing dependencies."""
    print("\nTesting dependency imports...")
    
    try:
        from .dependencies import custom_offloading_utils
        from .dependencies import lora_utils
        from .dependencies import fp8_optimization_utils
        from .dependencies import safetensors_utils
        print("✓ Core utility dependencies imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import core utilities: {e}")
        return False
    
    try:
        from .dependencies import autoencoder_kl_causal_3d
        from .dependencies import text_encoder
        from .dependencies import vae
        from .dependencies import unet_causal_3d_blocks
        print("✓ Model dependencies imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import model dependencies: {e}")
        return False
    
    return True

def main():
    """Main test function."""
    print("Self-contained frame_pack import test")
    print("=" * 50)
    
    all_tests_passed = True
    
    all_tests_passed &= test_basic_imports()
    all_tests_passed &= test_packed_models()
    all_tests_passed &= test_dependencies()
    
    print("\n" + "=" * 50)
    if all_tests_passed:
        print("✓ All import tests passed! The self-contained package is ready.")
        return 0
    else:
        print("✗ Some import tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    exit(main())
