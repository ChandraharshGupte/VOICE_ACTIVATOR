import os
import argparse
import pathlib

def tflite_to_c_array(tflite_path, output_path=None, array_name="g_model", alignment=16):
    """
    Converts a .tflite model file into a C/C++ header array file ready for ESP32 / ESP32-S3 deployment.
    
    Args:
        tflite_path (str or Path): Path to the input .tflite file.
        output_path (str or Path, optional): Output header (.h) file path. Defaults to <model_name>.h.
        array_name (str): C array variable name. Default is 'g_model'.
        alignment (int): Memory alignment boundary (e.g. 16 for ESP32-S3 ESP-NN SIMD vector ops).
    """
    tflite_path = pathlib.Path(tflite_path)
    if not tflite_path.exists():
        raise FileNotFoundError(f"Input file not found: {tflite_path}")

    if output_path is None:
        output_path = tflite_path.with_suffix('.h')
    else:
        output_path = pathlib.Path(output_path)

    data = tflite_path.read_bytes()
    guard_name = output_path.stem.upper() + "_H"

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('// =============================================================================\n')
        f.write('// Auto-generated C Array header for TensorFlow Lite Micro / ESP32-S3\n')
        f.write(f'// Source model: {tflite_path.name}\n')
        f.write(f'// Size: {len(data)} bytes\n')
        f.write('// =============================================================================\n\n')
        f.write(f'#ifndef {guard_name}\n')
        f.write(f'#define {guard_name}\n\n')
        f.write('#include <stdint.h>\n\n')
        f.write(f'// Memory alignment for ESP32-S3 ESP-NN SIMD acceleration ({alignment}-byte alignment)\n')
        f.write('#if defined(__GNUC__) || defined(__clang__)\n')
        f.write(f'#define MODEL_ALIGN __attribute__((aligned({alignment})))\n')
        f.write('#else\n')
        f.write('#define MODEL_ALIGN\n')
        f.write('#endif\n\n')
        f.write('#ifdef __cplusplus\n')
        f.write('extern "C" {\n')
        f.write('#endif\n\n')
        f.write(f'MODEL_ALIGN const unsigned char {array_name}[] = {{\n')
        
        bytes_per_line = 12
        for i in range(0, len(data), bytes_per_line):
            chunk = data[i:i+bytes_per_line]
            hex_str = ', '.join([f'0x{b:02x}' for b in chunk])
            if i + bytes_per_line < len(data):
                hex_str += ','
            f.write(f'  {hex_str}\n')
            
        f.write('};\n\n')
        f.write(f'const unsigned int {array_name}_len = {len(data)};\n\n')
        f.write('#ifdef __cplusplus\n')
        f.write('}\n')
        f.write('#endif\n\n')
        f.write(f'#endif // {guard_name}\n')

    print(f"Successfully converted '{tflite_path.name}' -> '{output_path}' ({len(data)} bytes, {alignment}-byte aligned)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert TFLite model to C Header Array for ESP32-S3 microcontrollers.")
    parser.add_argument("input", nargs="?", default="outputs/models/best_dscnn_high_mfcc_int8.tflite", help="Path to input .tflite model")
    parser.add_argument("-o", "--output", default="outputs/models/model_data.h", help="Path to output header file")
    parser.add_argument("-n", "--name", default="g_model", help="C array variable name")
    parser.add_argument("-a", "--align", type=int, default=16, help="Byte alignment (default: 16 for ESP32-S3)")
    
    args = parser.parse_args()
    tflite_to_c_array(args.input, args.output, args.name, args.align)
