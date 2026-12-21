from edit18 import *
def graph(s):
    s=rep(s,'        self.bump_width = 0.1','        self.bump_width = 0.1\n        self._auto_height = False')
    s=rep(s,'    def input(self, socket, shift=0):','''    def displacement_heights(self, socket):
        # Cycles uses the input normal of Bump while differentiating the
        # displacement graph. Do not leak that bypass to a shared surface input.
        previous = self._auto_height
        try:
            self._auto_height = self.instanced
            return [self.input(socket, shift) for shift in range(3)]
        finally:
            self._auto_height = previous

    def input(self, socket, shift=0):''')
    s=rep(s,'key = (out.as_pointer(), shift, self.bump_width','key = (out.as_pointer(), shift, self._auto_height, self.bump_width')
    s=rep(s,'            require(not shift, "nested bump")','''            if self._auto_height:
                return normal()
            require(not shift, "nested bump")''')
    return rep(s,'[self.input(disp.inputs["Height"], shift) for shift in range(3)]','self.displacement_heights(disp.inputs["Height"])')
def compat(s):
    return rep(s,'[self.input(displacement.inputs["Height"], k) for k in range(3)]','self.displacement_heights(displacement.inputs["Height"])')
g='crates/neoblender-render/src/huge/instanced'
edit('paced','displacement',{'bench/huge/bridge/node_graph.py':graph,'bench/integrated/compat/compat_surface.py':compat})
