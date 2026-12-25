from manimlib import *

class SquareToCircle(Scene):
    def construct(self):
        circle = Circle()
        circle.set_fill(BLUE, opacity=0.5)
        circle.set_stroke(BLUE_E, width=4)

        square = Square()

        self.play(ShowCreation(square))
        self.wait(0.5)
        self.play(ReplacementTransform(square, circle))
        self.wait(1)
