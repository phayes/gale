# Host

The host is the program that runs your shaders, such as a game. These
modules define what it sends to the GPU, so that every effect can read the
same data. For example, a game can upload its player and a falling crate
once per frame, and grass, leaves and smoke all react to both.

You don't need this folder to use Gale. Every effect takes plain values, so
you can keep your own buffers and layouts. The functions here only save you
from writing the same loops.

You still declare the buffers, in any group and binding you like, and pass
a pointer to them. Pointers to storage buffers need the WGSL language feature
`unrestricted_pointer_parameters`. In a browser, check for it first:

```js
navigator.gpu?.wgslLanguageFeatures?.has('unrestricted_pointer_parameters')
```

Each module shows what to do without it.

## Modules

- scene
- scene_grid
