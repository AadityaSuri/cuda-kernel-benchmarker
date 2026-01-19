# Contributing to CUDA Kernel Benchmarker

Thank you for your interest in contributing! We welcome contributions from the community.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- A clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Your environment (GPU model, CUDA version, OS)
- Any relevant error messages or logs

### Suggesting Features

We love new ideas! Please create an issue with:
- A clear description of the feature
- Use cases and benefits
- Any implementation ideas you have

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make your changes**
   - Follow the existing code style
   - Add comments where helpful
   - Update documentation as needed

4. **Test your changes**
   - Test on multiple GPUs if possible
   - Verify existing functionality still works

5. **Commit your changes**
   ```bash
   git commit -m "Add feature: your feature description"
   ```

6. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **Open a Pull Request**
   - Provide a clear description of changes
   - Reference any related issues
   - Explain the benefit of the change

## Development Guidelines

### Code Style

**Python:**
- Follow PEP 8 style guide
- Use meaningful variable names
- Add docstrings for functions
- Keep functions focused and small

**CUDA:**
- Follow NVIDIA's CUDA style guide
- Add comments explaining optimizations
- Keep kernels well-documented

### Documentation

- Update README.md if you add features
- Update USER_GUIDE.md with new usage examples
- Add comments in code for complex logic
- Document any new metrics or outputs

### Testing

- Test on different GPU architectures when possible
- Verify backward compatibility
- Check that visualization still works
- Ensure all example kernels still compile

## Areas We'd Love Help With

- **Example Kernels**: More diverse algorithm examples
- **Documentation**: Tutorials, guides, blog posts
- **Visualization**: New chart types, better layouts
- **Testing**: Automated test suite
- **Platform Support**: Windows compatibility, ROCm support
- **Performance**: Optimization of the tool itself
- **Features**: Support for more profiling tools

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Keep discussions on-topic

## Questions?

Feel free to:
- Open an issue for discussion
- Start a GitHub Discussion
- Reach out to maintainers

Thank you for contributing! 🚀
