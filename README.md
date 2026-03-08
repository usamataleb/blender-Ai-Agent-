# Blender AI Agent

A powerful, native, and robust AI generation add-on for Blender. It allows you to generate 3D geometry, materials, and lighting directly inside Blender using local LLMs (via Ollama) or online APIs (OpenAI, Anthropic) using natural language prompts.

## Features
- **Local AI Processing**: Fully supports `Qwen2.5-Coder`, `Deepseek-R1`, `Llama3.2` and other models via local Ollama integration. Zero privacy concerns.
- **Online Providers**: API integration for OpenAI (`gpt-4o`) and Anthropic Claude 3.5.
- **Auto-Correction Loop**: Built-in AI auto-correction. If the generated code throws an error in Blender, the traceback is automatically fed back to the LLM to fix and rewrite the script instantly.
- **Styling Presets**: Append "Cyberpunk", "Realistic", "Low Poly", and more instantly to your prompts via a dropdown menu.
- **Modular Multi-File Add-on**: Clean codebase leveraging best practices. Designed for easy extension by adding new Blender operators or prompts.
- **Undo Support**: Generators run securely wrapped in Blender's undo system, letting you `Ctrl-Z` if you dislike a generation.

## Installation

### Method 1: Installing the Add-on (Recommended)
1. Download `BlenderAIAgent.zip` from this repository.
2. Open Blender.
3. Go to `Edit` > `Preferences` > `Add-ons`.
4. Click `Install...` in the top right corner.
5. Select the downloaded `BlenderAIAgent.zip` file.
6. Enable the "Blender AI Agent" checkbox.

### Method 2: Running as a Script
If you prefer running it from the Text Editor:
1. Open the `.blend` file.
2. Open the Scripting tab.
3. Paste the contents of `BlenderAiV4.py` and run it.

## Usage
Once installed, open the **3D Viewport** and press `N` to pop open the sidebar. Click on the **AI Agent** tab.

Enter an instruction, configure your model source, and hit **Generate**.

## Requirements
To use Local Models:
- [Ollama](https://ollama.com/) must be installed and running on default port `11434`.
- Pull a code model inside your terminal before starting (e.g. `ollama run qwen2.5-coder:7b`).

To use Online Models:
- You must supply a valid API key in the Add-on sidebar interface.

## Contributing
Pull requests are welcome. Make sure your Python changes compile without syntax errors natively inside Blender's embedded Python environment.
