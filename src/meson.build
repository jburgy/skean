py = import('python').find_installation()

py.extension_module(
    'skean',
    'skean.pyx',
    dependencies : py.dependency(),
    install : true,
)
py.install_sources('skean.pyi')
