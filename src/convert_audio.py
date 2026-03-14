import subprocess

def convert_audio(input_file, output_file):

    cmd = [

        "ffmpeg",

        "-i", input_file,

        "-ac", "1",

        "-ar", "16000",

        output_file

    ]

    subprocess.run(cmd)