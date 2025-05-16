- Do not use `isinstance` for custom classes.
Use methods of those classes instead.
- Create custom error classes and raise those instead of raising native errors or using `sys.exit`
- Do not fall back onto simpler methods. Just raise an error and supply a command to run instead to use the simpler method.
